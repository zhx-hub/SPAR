"""RT-DETR-native port of source-text supervision and visual-prior recovery.

Import runtime.configure() BEFORE this module. The original YOLO TAL loss,
convolutional classifiers, and training loop are deliberately not used here.
"""
import argparse
import gc
import hashlib
import json
import os
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

import ultralytics
from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import unwrap_model

from semantic_augment import zoom_out_sources
from semantic_transport import sinkhorn_divergence
from text_data import (
    TextAwareRTDETRDataset, TextTargetRegistry, export_recovered_checkpoint,
    image_digest, load_bank, ordered_names, read_train_list,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HERE = PROJECT_ROOT / 'work/goodwill'
STAGE1 = PROJECT_ROOT / 'checkpoints/stage1/goodwill.pt'
STAGE1_SNAPSHOT = STAGE1
FOUNDATION = PROJECT_ROOT / 'checkpoints/rtdetr-l-coco.pt'
DATA = HERE / 'data/selection_B.yaml'
TRAIN_LIST = HERE / 'data/source_train.txt'
BANK = HERE / 'assets/bank.pt'
TEACHER_TARGETS = HERE / 'assets/teacher.pt'



@dataclass
class Method:
    text_weight: float = 0.2
    transport_weight: float = 2.0
    text_basis: str = 'clip'  # disabled / clip_uniform are attribution controls
    consistency_weight: float = 1.0
    style_strength: float = 0.5
    background_strength: float = 0.7
    zoom_probability: float = 0.5
    classifier_radius: float = 0.1
    classifier_lr_multiplier: float = 10.0
    freeze_bn: bool = True
    distillation_temperature: float = 2.0


def load_source_text(data=None):
    data = DATA if data is None else data
    names = ordered_names(yaml.safe_load(Path(data).read_text())['names'])
    prototypes, _, bank = load_bank(BANK, names)
    if ordered_names(bank['class_names']) != names:
        raise ValueError('Text-bank class order differs from RT-DETR classes.')
    registry = TextTargetRegistry(bank)
    targets = torch.load(TEACHER_TARGETS, map_location='cpu', weights_only=True)
    if not targets.get('source_selection_only'):
        raise ValueError('Expected a CLIP teacher selected exclusively on source data.')
    vocabulary_hash = hashlib.sha256(json.dumps(registry.vocab).encode()).hexdigest()
    if targets['vocab_sha256'] != vocabulary_hash:
        raise ValueError('CLIP target cache and persistent text IDs have different vocabularies.')
    if targets['manifest_hash'] != image_digest(read_train_list(TRAIN_LIST)):
        raise ValueError('CLIP cache was not built exclusively from the confirmed source training list.')
    probabilities = targets['probabilities_by_structure'].float()
    if probabilities.shape != (len(registry.vocab), len(names)):
        raise ValueError('Incorrect CLIP probability dimensions.')
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('Invalid CLIP probabilities.')
    # The vocabulary also contains appearance/domain strings. Their unused
    # structure-target rows are intentionally zero in the original cache.
    structures = set()
    for image in registry.records.values():
        instances = image['instances']
        for instance in instances.values() if isinstance(instances, dict) else instances:
            structures.add(registry.text_to_id[instance['text_keys']['structure']])
    sums = probabilities[sorted(structures)].sum(-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=1e-4):
        raise ValueError('Every source-object structure probability must sum to one.')
    return bank, prototypes, targets


def gt_targets(batch):
    ids = batch['batch_idx'].long().flatten()
    return dict(cls=batch['cls'].long().flatten(), bboxes=batch['bboxes'],
                batch_idx=ids, gt_groups=[int((ids == i).sum()) for i in range(len(batch['img']))])


class SemanticCriterion(RTDETRDetectionLoss):
    """Keep every native loss; supervise only real, Hungarian-matched queries.

    Native RTDETRDetectionModel removes DN-prefix queries before calling this
    criterion. A temporary matcher hook observes the exact final-layer native
    assignment; subsequent encoder/auxiliary assignments are not substituted.
    Plain tensor attributes avoid adding cache tensors to model/EMA state_dicts.
    """

    def __init__(self, prototypes, targets, method):
        super().__init__(nc=len(prototypes), use_vfl=True)
        self.method = method
        self.probabilities = targets['probabilities_by_structure'].float()
        self.reliability = targets['reliability'].float()
        text = targets.get('dictionary', prototypes[:, None]).float().mean(1)
        text = F.normalize(text - text.mean(0, keepdim=True), dim=-1)
        cost = (1 - text @ text.T).clamp_min(0)
        cost.fill_diagonal_(0)
        cost /= cost[~torch.eye(len(cost), dtype=torch.bool)].mean()
        if method.text_basis == 'clip_uniform':
            cost = 1 - torch.eye(len(cost))
        self.negative_costs = torch.stack([
            cost[torch.arange(len(cost)) != c][:, torch.arange(len(cost)) != c]
            for c in range(len(cost))
        ])
        self.context = None
        self.last = {}

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        captured = []
        handle = self.matcher.register_forward_hook(lambda _m, _a, result: captured.append(result))
        try:
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
        finally:
            handle.remove()
        if not self.training or self.context is None:
            return losses
        context, self.context = self.context, None
        assignments = captured[0]  # final decoder layer, before auxiliary/DN losses
        logits, global_gt = [], []
        teacher_logits = []
        teacher = context.get('teacher')
        teacher_matches = None
        if teacher is not None:
            teacher_matches = self.matcher(teacher[0], teacher[1], batch['bboxes'], batch['cls'], batch['gt_groups'])
        for image, (query, gt) in enumerate(assignments):
            query, gt = query.to(preds[1].device), gt.to(preds[1].device)
            if not len(query):
                continue
            if not torch.equal(batch['batch_idx'][gt], torch.full_like(gt, image)):
                raise RuntimeError('Hungarian GT indices no longer agree with persistent source text IDs.')
            logits.append(preds[1][-1, image, query].float())
            global_gt.append(gt)
            if teacher_matches is not None:
                tq, tg = [x.to(query.device) for x in teacher_matches[image]]
                lookup = torch.full((len(batch['cls']),), -1, dtype=torch.long, device=query.device)
                lookup[tg] = tq
                if (lookup[gt] < 0).any():
                    raise RuntimeError('Source teacher did not match a student-supervised GT object.')
                teacher_logits.append(teacher[1][image, lookup[gt]].float())
        zero = preds[1].sum() * 0
        kd = transport = consistency = zero
        trusted_count = 0
        residual = zero.detach()
        if logits:
            z, gt = torch.cat(logits), torch.cat(global_gt)
            labels = batch['cls'][gt]
            text_ids = context['text_idx'][gt, 0].long()
            target = self.probabilities.to(z.device)[text_ids].detach()
            trusted = ((target.argmax(1) == labels) & (self.reliability.to(z.device)[text_ids] > 0)).float()
            trusted_count = int(trusted.sum())
            mask = F.one_hot(labels, self.nc).bool()
            temperature = float(self.method.distillation_temperature)
            if not np.isfinite(temperature) or temperature <= 0:
                raise ValueError("Distillation temperature must be finite and positive.")
            if self.method.text_basis == 'clip_uniform':
                mass = target.gather(1, labels[:, None])
                target = mass * mask + (1 - mass) * (~mask) / (self.nc - 1)
            elif self.method.text_basis not in {'clip', 'disabled'}:
                raise ValueError('Unknown text-basis control.')
            if self.method.text_basis != 'disabled':
                kd = (F.kl_div((z / temperature).log_softmax(1), target, reduction='none').sum(1)
                      * trusted).mean() * temperature**2
                if self.method.transport_weight:
                    p = (z / temperature).masked_fill(mask, -1e4).softmax(1)[~mask].view(len(z), -1)
                    q = target.masked_fill(mask, 0)[~mask].view(len(z), -1)
                    q = q / q.sum(-1, keepdim=True).clamp_min(1e-8)
                    distance, errors = sinkhorn_divergence(p, q, self.negative_costs.to(z.device)[labels], .2, 80)
                    residual = errors.max()
                    if residual.detach() > .02:
                        raise FloatingPointError('Semantic Sinkhorn marginal error exceeds 0.02.')
                    transport = (distance * trusted).mean() * temperature**2
            if teacher_logits:
                consistency = F.kl_div((z / temperature).log_softmax(1),
                                       (torch.cat(teacher_logits) / temperature).softmax(1),
                                       reduction='batchmean') * temperature**2
        ramp = min(1., (context['epoch'] + 1) / 2)
        losses['loss_text_kd'] = self.method.text_weight * ramp * kd
        losses['loss_semantic_transport'] = self.method.transport_weight * ramp * transport
        losses['loss_source_consistency'] = self.method.consistency_weight * consistency
        # Native RT-DETR already normalizes its losses: no extra YOLO batch multiplier.
        self.last = dict(distillation_temperature=float(self.method.distillation_temperature), kd=float(kd.detach()), transport=float(transport.detach()),
                         consistency=float(consistency.detach()), matched_objects=sum(len(x) for x in global_gt),
                         trusted_objects=trusted_count, transport_residual=float(residual),
                         dn_queries=0 if dn_bboxes is None else int(dn_bboxes.shape[2]),
                         regular_queries=int(preds[1].shape[2]), native_loss_terms=len(losses)-3)
        return losses


class DatasetBValidator(RTDETRValidator):
    """Dataset B AP using original pixel geometry and the maxDets=100 protocol."""

    def get_model(self, model, trainer=None):
        model = super().get_model(model, trainer)
        if trainer is None:
            if isinstance(model, (str, Path)):
                model = RTDETR(str(model)).model.float()
            # The installed THOP profiler leaves hooks on shared RT-DETR ReLU
            # modules during verbose fusion. Fuse without invoking that profiler.
            model.fuse(verbose=False)
        return model

    def init_metrics(self, model):
        self.gdict = None
        super().init_metrics(model)
        # Generic YOLO JSON GT scaling assumes a common resize factor. RT-DETR
        # stretches both axes: construct GT directly from original label records.
        self.gdict = dict(images=[], annotations=[], categories=[{'id': i} for i in self.class_map])
        for image_id, label in enumerate(self.dataloader.dataset.labels):
            h, w = label['shape']
            self.gdict['images'].append(dict(id=image_id, width=w, height=h))
            for cls, (cx, cy, bw, bh) in zip(label['cls'].flatten(), label['bboxes']):
                bbox = [(float(cx)-float(bw)/2)*w, (float(cy)-float(bh)/2)*h, float(bw)*w, float(bh)*h]
                self.gdict['annotations'].append(dict(id=len(self.gdict['annotations'])+1, image_id=image_id,
                    category_id=self.class_map[int(cls)], bbox=bbox, area=bbox[2]*bbox[3], iscrowd=0))
        self.build_gdict = False
        self.last_values = {'AP_all': 0., 'AP_50': 0., 'AP_75': 0.}

    def preprocess(self, batch):
        if torch.is_grad_enabled():
            raise RuntimeError('Dataset B must remain validation-only.')
        batch = super().preprocess(batch)
        if tuple(batch['img'].shape[-2:]) != (640, 640):
            raise ValueError('RT-DETR comparison requires 640x640 inference.')
        return batch

    def coco_evaluate(self, stats, pred_json, anno_json, *args, **kwargs):
        from faster_coco_eval import COCO, COCOeval_faster
        if pred_json:
            gt = COCO(anno_json, print_function=lambda *_: None)
            metric = COCOeval_faster(gt, gt.loadRes(pred_json), iouType='bbox', print_function=lambda *_: None)
            metric.params.maxDets = [1, 10, 100]
            metric.evaluate()
            metric.accumulate()
            metric.summarize()
            self.last_values = {k: float(v) for k, v in metric.stats_as_dict.items()}
        values = self.last_values
        stats.update({'metrics/mAP50-95(B)': values['AP_all'], 'metrics/mAP50(B)': values['AP_50'],
                      'metrics/AP75(B)': values['AP_75'], 'fitness': values['AP_all']})
        (self.save_dir / 'dataset_B_metrics.json').write_text(json.dumps(values, indent=2)+'\n')
        return stats


def source_style(batch, method):
    image = batch['img']
    b, _, h, w = image.shape
    if method.style_strength:
        s = method.style_strength
        gamma = torch.empty(b, 1, 1, 1, device=image.device).uniform_(-s, s).exp()
        gain = torch.empty(b, 3, 1, 1, device=image.device).uniform_(-s/2, s/2).exp()
        sigma = torch.rand(b, 1, 1, 1, device=image.device) * s * .06
        styled = (image.clamp_min(1e-4).pow(gamma) * gain + torch.randn_like(image)*sigma).clamp(0, 1)
        image = torch.where(torch.rand(b, 1, 1, 1, device=image.device) < .5, styled, image)
    if method.background_strength:
        foreground = image.new_zeros(b, 1, h, w)
        for index, box in zip(batch['batch_idx'].long(), batch['bboxes']):
            cx, cy, bw, bh = box.tolist()
            x1, x2 = max(0, int((cx-.65*bw)*w)), min(w, int((cx+.65*bw)*w)+1)
            y1, y2 = max(0, int((cy-.65*bh)*h)), min(h, int((cy+.65*bh)*h)+1)
            foreground[index, :, y1:y2, x1:x2] = 1
        foreground = F.avg_pool2d(foreground, 31, 1, 15)
        texture = F.interpolate(torch.rand(b, 3, 8, 8, device=image.device), size=(h, w), mode='bilinear', align_corners=False)
        alpha = method.background_strength * (torch.rand(b, 1, 1, 1, device=image.device)<.5) * (1-foreground)
        image = image*(1-alpha) + texture*alpha
    return {**batch, 'img': image}


class SemanticRTDETRTrainer(RTDETRTrainer):
    def __init__(self, *args, method=None, **kwargs):
        self.method = method or Method()
        self.bank, self.prototypes, self.text_targets = load_source_text()
        self.expected_images = read_train_list(TRAIN_LIST)
        super().__init__(*args, **kwargs)
        if self.args.imgsz != 640 or self.args.multi_scale:
            raise ValueError('This comparison uses fixed 640x640 inputs.')

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None and ordered_names(weights.names) != ordered_names(self.data['names']):
            raise ValueError('Stage 1 checkpoint must already contain the same 14 source classes in order.')
        model = super().get_model(cfg, weights, verbose=False)
        if not isinstance(model, RTDETRDetectionModel) or not isinstance(model.model[-1].enc_score_head, nn.Linear):
            raise TypeError('Expected a native RT-DETR model with linear query classifiers.')
        return model

    def build_dataset(self, img_path, mode='val', batch=None):
        if mode != 'train':
            return super().build_dataset(img_path, mode, batch)
        return TextAwareRTDETRDataset(img_path=img_path, imgsz=640, batch_size=batch, augment=True,
            hyp=copy(self.args), rect=False, cache=False, single_cls=False, data=self.data,
            fraction=1., text_bank=self.bank)

    def get_validator(self):
        return DatasetBValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def build_optimizer(self, model, name='auto', lr=.001, momentum=.9, decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        head = unwrap_model(model).model[-1]
        self.classifiers = [head.enc_score_head, *head.dec_score_head]
        # Keep the original source anchor if native OOM recovery rebuilds the optimizer.
        if not hasattr(self, 'classifier_sources'):
            self.classifier_sources = [m.weight.detach().clone() for m in self.classifiers]
        class_weights = {id(m.weight) for m in self.classifiers}
        for group in list(optimizer.param_groups):
            selected = [p for p in group['params'] if id(p) in class_weights]
            group['params'] = [p for p in group['params'] if id(p) not in class_weights]
            if selected:
                options = {k: v for k, v in group.items() if k not in {'params', 'initial_lr'}}
                options.update(params=selected, lr=group['lr']*self.method.classifier_lr_multiplier)
                optimizer.add_param_group(options)
        # Post-step projection runs before native optimizer_step updates the EMA.
        optimizer.register_step_post_hook(lambda *_: self.project_classifiers())
        return optimizer

    @torch.no_grad()
    def project_classifiers(self):
        for classifier, source in zip(self.classifiers, self.classifier_sources):
            delta = classifier.weight-source
            radius = self.method.classifier_radius*source.norm(dim=1, keepdim=True)
            delta *= (radius/delta.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1)
            classifier.weight.copy_(source+delta)

    def _setup_train(self):
        super()._setup_train()
        actual = [str(Path(p).resolve()) for p in self.train_loader.dataset.im_files]
        if len(actual) != len(self.expected_images) or set(actual) != set(self.expected_images):
            raise ValueError('RT-DETR loader changed the confirmed Dataset A membership.')
        model = unwrap_model(self.model)
        # Teacher/EMA stay native and carry no text-bank module or extra parameters.
        self.source_teacher = deepcopy(model).eval().requires_grad_(False) if self.method.consistency_weight else None
        if hasattr(model, 'criterion'):
            del model.criterion
        model.criterion = SemanticCriterion(self.prototypes, self.text_targets, self.method)
        self.ema.ema.criterion = RTDETRDetectionLoss(nc=model.nc, use_vfl=True)
        self.optimizer.zero_grad(set_to_none=True)
        record = dict(method=asdict(self.method), model='RT-DETR-L', source_images=len(actual),
            validation_images=len(self.test_loader.dataset), input_size=[640,640], physical_gpu_uuid=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
            ultralytics_version=ultralytics.__version__, ultralytics_file=ultralytics.__file__,
            protocol='Source A gradients; B validation-based model selection; B is not an untouched test set.',
            port_difference='Native Linear classifier weights use projected AdamW updates, replacing the YOLO convolutional mapper.',
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        (self.save_dir/'method.json').write_text(json.dumps(record, indent=2)+'\n')

    def _model_train(self):
        super()._model_train()
        if self.method.freeze_bn:
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        batch = zoom_out_sources(batch, self.method.zoom_probability, .15, .6, self.epoch)
        teacher = None
        if self.source_teacher is not None:
            with torch.no_grad():
                raw = self.source_teacher(batch['img'])[1]
                teacher = (raw[0][-1].detach(), raw[1][-1].detach())
        batch = source_style(batch, self.method)
        unwrap_model(self.model).criterion.context = dict(text_idx=batch['text_idx'], teacher=teacher, epoch=self.epoch)
        return batch


def make_trainer(name='rtdetr_l_semantic', epochs=20, batch=4, workers=4, method=None):
    overrides = dict(model=str(STAGE1), data=str(DATA), project=str(HERE/'runs'), name=name, exist_ok=False,
        imgsz=640, epochs=epochs, batch=batch, workers=workers, device=0, optimizer='AdamW',
        lr0=1e-5, lrf=.01, weight_decay=.0001, warmup_epochs=0., warmup_bias_lr=0.,
        nbs=32, amp=False, deterministic=False, channels_last=False, compile=False,
        multi_scale=False, rect=False, cache=False, patience=6, seed=0,
        mosaic=0., mixup=0., cutmix=0., copy_paste=0., close_mosaic=0,
        scale=.15, translate=.1, fliplr=.5, hsv_h=.015, hsv_s=.7, hsv_v=.4,
        save=True, save_period=-1, save_json=True, plots=False, conf=.001, max_det=100)
    trainer = SemanticRTDETRTrainer(overrides=overrides, method=method)

    def record_aux(t):
        last = unwrap_model(t.model).criterion.last
        if last:
            with (t.save_dir/'semantic_metrics.jsonl').open('a') as f:
                f.write(json.dumps(dict(epoch=t.epoch+1, **last))+'\n')
    trainer.add_callback('on_train_batch_end', record_aux)

    def record_checkpoints(t):
        existing = {key: str(path) for key, path in [('best', t.best), ('last', t.last)] if path.is_file()}
        path = t.save_dir/'checkpoints.json'
        state = json.loads(path.read_text()) if path.is_file() else {}
        state.update(status='training', completed_epochs=t.epoch+1, stage2=existing, deployment=None)
        path.write_text(json.dumps(state, indent=2)+'\n')
    trainer.add_callback('on_model_save', record_checkpoints)
    return trainer


def evaluate(checkpoint, name, batch=4):
    model = RTDETR(str(checkpoint))
    validator = DatasetBValidator(args=dict(data=str(DATA), imgsz=640, batch=batch, device=0,
        workers=2, save_json=True, plots=False, conf=.001, max_det=100, rect=False,
        channels_last=False, project=str(HERE/'evaluations'), name=name))
    validator(model=model.model)
    result = dict(checkpoint=str(checkpoint), dataset='B validation only', imgsz=640,
                  AP50_95=100*validator.last_values['AP_all'], AP50=100*validator.last_values['AP_50'],
                  AP75=100*validator.last_values['AP_75'], save_dir=str(validator.save_dir))
    (validator.save_dir/'evaluation_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    return result


def recover(checkpoint, fraction=.3):
    checkpoint = Path(checkpoint)
    destination = checkpoint.with_name(checkpoint.stem+'_recovered.pt')
    return export_recovered_checkpoint(checkpoint, FOUNDATION, fraction, destination)
