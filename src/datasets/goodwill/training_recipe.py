"""Historical training/validation factory; paths supplied by the portable runner."""
import json, os, random, time
from copy import copy, deepcopy
from pathlib import Path
from spar.common import digest, write
ROOT = None
PHYSICAL_GPU = None

def classes(a, plan):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from ultralytics.data.build import seed_worker
    from ultralytics.models.utils.loss import RTDETRDetectionLoss
    from ultralytics.utils.torch_utils import unwrap_model

    class StudyValidator(a.DatasetBValidator):
        """Identical original-coordinate/maxDets=100 AP for A holdout and B."""
        def init_metrics(self, model):
            super().init_metrics(model)
            self.voc_values = {}
            for image,label in zip(self.gdict['images'],self.dataloader.dataset.labels):
                image['file_name'] = Path(label['im_file']).name

        def coco_evaluate(self, stats, pred_json, anno_json, *args, **kwargs):
            from faster_coco_eval import COCO, COCOeval_faster
            self.last_values = {'AP_all': 0., 'AP_50': 0., 'AP_75': 0.}
            if pred_json:
                gt = COCO(anno_json, print_function=lambda *_: None)
                metric = COCOeval_faster(gt, gt.loadRes(pred_json), iouType='bbox', print_function=lambda *_: None)
                metric.params.maxDets = [1, 10, 100]
                metric.evaluate(); metric.accumulate(); metric.summarize()
                self.last_values = {k: float(v) for k,v in metric.stats_as_dict.items()}
            values = self.last_values
            stats.update({'metrics/mAP50-95(B)': values['AP_all'], 'metrics/mAP50(B)': values['AP_50'],
                          'metrics/AP75(B)': values['AP_75'], 'fitness': values['AP_all']})
            # Metric key strings above are required by the inherited legacy
            # validator; dataset identity is explicit in every study record.
            write(self.save_dir/'metrics.json', values)
            if not self.training:
                from voc_metrics import evaluate_voc
                self.voc_values = evaluate_voc(pred_json,self.gdict)
                write(self.save_dir/'voc_metrics.json',self.voc_values)
            return stats

    class EpochLoader(DataLoader):
        def reset(self):
            # A fresh ordinary DataLoader iterator is constructed each epoch.
            pass

    class StudyTrainer(a.SemanticRTDETRTrainer):
        def __init__(self, variant, seed, batch, probe=False, **kwargs):
            self.variant, self.study_seed, self.requested_batch = variant, seed, batch
            self.probe = probe
            self.variant_config = plan['variants'][variant]
            super().__init__(method=a.Method(**self.variant_config['method']), **kwargs)
            self._batches = 0
            self.add_callback('on_train_epoch_start', self.epoch_start)
            self.add_callback('on_train_batch_end', self.batch_end)
            self.add_callback('on_fit_epoch_end', self.epoch_end)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
            assert rank in {-1, 0}
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            generator = torch.Generator().manual_seed(400000+self.study_seed)
            return EpochLoader(dataset, batch_size=batch_size, shuffle=mode=='train',
                num_workers=plan['workers'] if mode=='train' else 2, pin_memory=True,
                collate_fn=dataset.collate_fn, worker_init_fn=seed_worker,
                generator=generator, persistent_workers=False)

        def get_validator(self):
            return StudyValidator(self.test_loader, save_dir=self.save_dir,
                args=copy(self.args), _callbacks=self.callbacks)

        def _setup_train(self):
            super()._setup_train()
            assert self.batch_size == self.requested_batch
            actual = {str(Path(p).resolve()) for p in self.test_loader.dataset.im_files}
            expected = set(a.read_train_list(plan['splits']['target_B']))
            assert actual == expected and len(actual) == 1400
            assert not actual & set(a.read_train_list(plan['splits']['source_train']))
            # Always restore anchors from the original Stage1, also on resume.
            source = a.RTDETR(plan['stage1']).model.float().to(self.device).eval().requires_grad_(False)
            h = source.model[-1]
            self.classifier_sources = [m.weight.detach().clone() for m in [h.enc_score_head, *h.dec_score_head]]
            del self.source_teacher
            self.source_teacher = source if self.method.consistency_weight else None
            if self.source_teacher is None:
                del source
            if self.variant_config.get('permute_relation_geometry'):
                criterion = unwrap_model(self.model).criterion
                text = self.text_targets.get('dictionary', self.prototypes[:,None]).float().mean(1)
                text = torch.nn.functional.normalize(text-text.mean(0,keepdim=True),dim=-1)
                cost = (1-text@text.T).clamp_min(0)
                cost.fill_diagonal_(0)
                cost /= cost[~torch.eye(len(cost),dtype=torch.bool)].mean()
                permutation = torch.roll(torch.arange(len(cost)), 3)
                cost = cost[permutation][:,permutation]
                criterion.negative_costs = torch.stack([cost[torch.arange(len(cost))!=c][:,torch.arange(len(cost))!=c]
                                                       for c in range(len(cost))])
            if self.resume:
                ckpt = torch.load(self.args.resume,map_location='cpu',weights_only=False)
                assert ckpt['study_plan_sha256'] == digest(ROOT/'experiment_plan.json')
                unwrap_model(self.model).load_state_dict(ckpt['student_state'],strict=True)
                rng = ckpt['rng']
                random.setstate(rng['python']); np.random.set_state(rng['numpy'])
                torch.set_rng_state(rng['torch']); torch.cuda.set_rng_state_all(rng['cuda'])
                del ckpt
            write(self.save_dir/'method.json', dict(variant=self.variant, seed=self.study_seed,
                method=self.variant_config, source_images=6153, source_selection_images=0, target_selection_images=1400,
                target_images=1400, selection='Target B validation COCO AP50-95; gradients from A only', physical_gpu=PHYSICAL_GPU,
                input_size=640, precision='FP32; TF32 disabled',
                physical_batch=self.batch_size,effective_batch=32, source_anchor_fixed_on_resume=True,
                trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad)))

        def epoch_start(self, trainer):
            self._batches = 0
            # Epoch-keyed loader seeds make source ordering and augmentation
            # streams reproducible after epoch-boundary recovery.
            self.train_loader.generator.manual_seed(400000+self.study_seed+10000*self.epoch)
            self._started = time.monotonic()

        def batch_end(self, trainer):
            self._batches += 1
            assert self.batch_size == self.requested_batch, 'Automatic OOM batch change invalidates matched comparisons'
            assert torch.isfinite(self.loss).all()
            if self._batches==1 or self._batches%25==0:
                state = dict(state='training', variant=self.variant, seed=self.study_seed,
                    physical_gpu=PHYSICAL_GPU, pid=os.getpid(), epoch=self.epoch+1, max_epochs=self.epochs,
                    batches_completed=self._batches,batches_per_epoch=len(self.train_loader),
                    optimizer_updates=self.ema.updates,physical_batch=self.batch_size,effective_batch=32,
                    loss=float(self.loss.detach()),semantic=unwrap_model(self.model).criterion.last,
                    peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,timestamp=time.time())
                write(ROOT/f'status_gpu{PHYSICAL_GPU}.json',state)
                if PHYSICAL_GPU == 2:
                    write(ROOT/'status.json',state)
                print(json.dumps(state),flush=True)

        def epoch_end(self, trainer):
            (self.save_dir/'predictions.json').unlink(missing_ok=True)

        def save_model(self):
            if self.probe:
                return False
            # Full precision, live student + EMA + optimizer. Native half-EMA
            # checkpoints do not preserve the exact student/optimizer pair.
            def cpu(value):
                if torch.is_tensor(value): return value.detach().cpu().clone()
                if isinstance(value,dict): return {k:cpu(v) for k,v in value.items()}
                if isinstance(value,list): return [cpu(v) for v in value]
                if isinstance(value,tuple): return tuple(cpu(v) for v in value)
                return value
            student = unwrap_model(self.model)
            for state in [student.state_dict(),self.ema.ema.state_dict()]:
                assert all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)), 'Non-finite checkpoint'
            ema = deepcopy(self.ema.ema).cpu().float()
            ema.criterion = None
            compact = dict(model=None,ema=ema,epoch=self.epoch,updates=self.ema.updates,
                best_fitness=self.best_fitness,train_args=vars(self.args),
                train_metrics={**self.metrics,'fitness':self.fitness},
                study_plan_sha256=digest(ROOT/'experiment_plan.json'),variant=self.variant,seed=self.study_seed)
            self.wdir.mkdir(parents=True,exist_ok=True)
            if self.fitness == self.best_fitness:
                temp=self.best.with_suffix('.pt.tmp');torch.save(compact,temp);temp.replace(self.best)
                write(self.save_dir/'best_selection_epoch.json',dict(epoch=self.epoch+1,AP50_95=100*self.fitness))
            resume = {**compact, 'student_state':cpu(student.state_dict()),
                'optimizer':cpu(self.optimizer.state_dict()),'scaler':self.scaler.state_dict(),
                'rng':dict(python=random.getstate(),numpy=np.random.get_state(),
                           torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())}
            temp=self.last.with_suffix('.pt.tmp');torch.save(resume,temp);temp.replace(self.last)
            return True

        def final_eval(self):
            # Separate, identically configured standalone evaluations follow
            # checkpoint freezing; do not strip the atomic recovery checkpoint.
            return None

    return StudyTrainer, StudyValidator
