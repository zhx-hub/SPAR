"""Aspect-preserving short800/max1333 RT-DETR evaluation against original VOC XML."""
from copy import copy
import json
from pathlib import Path
import time

import torch
from ultralytics import RTDETR
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops
from dwd_metrics import voc07
from paper_geometry import GEOMETRY, PaperRTDETRDataset


class VOCValidator(RTDETRValidator):
    def build_dataset(self, img_path, mode='val', batch=None):
        return PaperRTDETRDataset(img_path=img_path, imgsz=1344, batch_size=batch,
            augment=False, hyp=copy(self.args), rect=True, cache=False, data=self.data, fraction=1.)

    def get_model(self, model, trainer=None):
        model = super().get_model(model, trainer)
        if trainer is None:
            if isinstance(model, (str, Path)):
                model = RTDETR(str(model)).model.float()
            # Avoid the installed profiler's shared-ReLU hooks during fusion.
            model.fuse(verbose=False)
        return model

    def init_metrics(self, model):
        super().init_metrics(model)
        self.gdict = None
        self.build_gdict = False
        manifest = Path(self.data['voc_manifest'])
        key = (str(manifest), manifest.stat().st_mtime_ns)
        if getattr(self, '_manifest_key', None) != key:
            self._manifest_key = key
            self.records = json.loads(manifest.read_text())
            self.record_ids = {r['image_id'] for r in self.records}
            self._coco_gt = None
        actual = {Path(p).stem for p in self.dataloader.dataset.im_files}
        if actual != self.record_ids or len(actual) != len(self.records):
            raise ValueError('Validation loader and original XML manifest differ.')
        self.last_values = {}

    def preprocess(self, batch):
        assert not torch.is_grad_enabled(), 'Validation is read-only.'
        batch = super().preprocess(batch)
        self.input_shape = tuple(batch['img'].shape[-2:])
        assert all(side % 32 == 0 and side <= 1344 for side in self.input_shape)
        return batch

    def postprocess(self, preds):
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        boxes, scores, labels = preds.split((4, 1, 1), dim=-1)
        h, w = self.input_shape
        boxes = ops.xywh2xyxy(boxes)*boxes.new_tensor([w, h, w, h])
        scores, labels = scores.squeeze(-1), labels.squeeze(-1)
        masks = [(s > self.args.conf).nonzero().squeeze(1)[:self.args.max_det] for s in scores]
        return [dict(bboxes=b[m], conf=s[m], cls=c[m]) for b, s, c, m in zip(boxes, scores, labels, masks)]

    def scale_preds(self, predn, pbatch):
        # Remove aspect-preserving resize/padding, instead of native square-stretch scaling.
        return DetectionValidator.scale_preds(self, predn, pbatch)

    def pred_to_json(self, predn, pbatch):
        return DetectionValidator.pred_to_json(self, predn, pbatch)

    def eval_json(self, stats):
        from faster_coco_eval import COCO, COCOeval_faster
        started = time.perf_counter()
        if not all(str(p['image_id']) in self.record_ids for p in self.jdict):
            raise ValueError('Predictions reference images outside this validation manifest.')
        result = voc07(self.jdict, self.records, classes=20)
        selected = self.data.get('eval_class_ids', list(range(20)))
        result['VOC07_mAP50'] = sum(result['VOC07_per_class_AP50'][i] for i in selected)/len(selected)
        result['evaluated_class_ids'] = selected
        result['evaluated_class_names'] = [self.data['names'][i] for i in selected]
        result['VOC07_per_class_AP50'] = {self.data['names'][i]: result['VOC07_per_class_AP50'][i] for i in selected}
        if self.jdict:
            if self._coco_gt is None:
                self.numbered = {r['image_id']: i+1 for i, r in enumerate(self.records)}
                annotations = []
                for record in self.records:
                    for obj in record['objects']:
                        if obj['class_id'] not in selected:continue
                        x1, y1, x2, y2 = obj['xyxy']
                        annotations.append(dict(id=len(annotations)+1,
                            image_id=self.numbered[record['image_id']], category_id=obj['class_id']+1,
                            bbox=[x1, y1, x2-x1, y2-y1], area=(x2-x1)*(y2-y1),
                            iscrowd=int(obj['difficult'])))
                gt = COCO()
                names = self.data['names']
                gt.dataset = dict(images=[dict(id=self.numbered[r['image_id']], width=r['width'],
                    height=r['height']) for r in self.records],
                    categories=[dict(id=i+1, name=names[i]) for i in selected], annotations=annotations)
                gt.createIndex()
                self._coco_gt = gt
            predictions = [{**p, 'image_id': self.numbered[str(p['image_id'])]} for p in self.jdict if p['category_id']-1 in selected]
            evaluator = COCOeval_faster(self._coco_gt, self._coco_gt.loadRes(predictions or [dict(image_id=1,category_id=selected[0]+1,bbox=[0,0,0,0],score=0.)]),
                iouType='bbox', print_function=lambda *_: None)
            evaluator.params.maxDets = [1, 10, 100]
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            values = evaluator.stats_as_dict
            result.update(AP50_95=100*float(values['AP_all']), AP50=100*float(values['AP_50']),
                          AP75=100*float(values['AP_75']))
        else:
            result.update(AP50_95=0., AP50=0., AP75=0.)
        result.update(predictions=len(self.jdict), source_or_target_manifest=self.data['voc_manifest'],
            geometry=GEOMETRY,
            COCO_max_detections=100, VOC_max_detections=self.args.max_det,
            cpu_evaluation_seconds=time.perf_counter()-started)
        self.last_values = result
        stats.update({'metrics/VOC07_mAP50(VOC)': result['VOC07_mAP50']/100,
            'metrics/COCO_AP50-95(VOC)': result['AP50_95']/100,
            'metrics/COCO_AP50(VOC)': result['AP50']/100,
            'metrics/COCO_AP75(VOC)': result['AP75']/100,
            'fitness': result['VOC07_mAP50']/100})
        (self.save_dir/'last_voc_metrics.json').write_text(json.dumps(result, indent=2)+'\n')
        return stats
