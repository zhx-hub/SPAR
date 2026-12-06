"""Published DWD VOC2007 AP50 and explicit COCO AP for the same predictions."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np


def voc07(predictions, records, classes=7):
    gt = {}
    npos = np.zeros(classes, dtype=int)
    for record in records:
        for label in range(classes):
            objects = [o for o in record['objects'] if o['class_id'] == label]
            boxes = np.asarray([o['original_voc_xyxy'] for o in objects], dtype=float).reshape(-1, 4)
            difficult = np.asarray([bool(o['difficult']) for o in objects], dtype=bool)
            gt[(record['image_id'], label)] = (boxes, difficult, np.zeros(len(objects), dtype=bool))
            npos[label] += (~difficult).sum()
    by_class = defaultdict(list)
    for prediction in predictions:
        by_class[int(prediction['category_id'])-1].append(prediction)
    aps = []
    for label in range(classes):
        ordered = sorted(by_class[label], key=lambda p: -p['score'])
        tp, fp = np.zeros(len(ordered)), np.zeros(len(ordered))
        # Best-IoU GT is independent of prior detections in the VOC protocol.
        # Compute it per image in NumPy, then mark the first score-ranked hit
        # on each non-difficult GT as TP. Later hits on the same GT are FP.
        # Stable global sorting above preserves the original score tie order.
        by_image = defaultdict(list)
        for i, prediction in enumerate(ordered):
            by_image[str(prediction['image_id'])].append(i)
        for image_id, positions in by_image.items():
            indices = np.asarray(positions, dtype=int)
            truth, difficult, _ = gt[(image_id, label)]
            fp[indices] = 1
            if not len(truth):
                continue
            boxes = np.asarray([ordered[i]['bbox'] for i in positions], dtype=float)
            # Add in the same order as the scalar implementation to retain
            # exact floating-point coordinates at the IoU threshold.
            boxes = np.column_stack((boxes[:,0]+1, boxes[:,1]+1,
                boxes[:,0]+boxes[:,2]+1, boxes[:,1]+boxes[:,3]+1))
            intersection = np.maximum(np.minimum(boxes[:,None,2:], truth[None,:,2:])-
                np.maximum(boxes[:,None,:2], truth[None,:,:2])+1, 0).prod(2)
            union = (boxes[:,2:]-boxes[:,:2]+1).prod(1)[:,None]+\
                (truth[:,2:]-truth[:,:2]+1).prod(1)[None,:]-intersection
            overlaps = intersection/np.maximum(union, 1e-12)
            best = overlaps.argmax(1)
            hit = overlaps[np.arange(len(indices)), best] > .5
            fp[indices[hit & difficult[best]]] = 0  # difficult hits are ignored
            eligible = np.flatnonzero(hit & ~difficult[best])
            if len(eligible):
                _, first = np.unique(best[eligible], return_index=True)
                winners = indices[eligible[first]]
                tp[winners], fp[winners] = 1, 0
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        recall = tp/max(int(npos[label]), 1)
        precision = tp/np.maximum(tp+fp, 1e-12)
        ap = sum(float(precision[recall >= threshold].max()) if np.any(recall >= threshold) else 0.
                 for threshold in np.linspace(0, 1, 11))/11
        aps.append(ap)
    return dict(VOC07_mAP50=100*float(np.mean(aps)), VOC07_per_class_AP50=[100*x for x in aps],
        protocol='VOC2007 11-point AP, IoU>0.5, inclusive original XML coordinates, difficult ignored',
        images=len(records), non_difficult_objects=npos.tolist())


def self_check():
    record = dict(image_id='toy', objects=[dict(class_id=0, original_voc_xyxy=[11, 21, 31, 41], difficult=0)])
    prediction = dict(image_id='toy', category_id=1, score=.9, bbox=[10, 20, 20, 20])
    assert abs(voc07([prediction], [record], classes=1)['VOC07_mAP50']-100) < 1e-8
    assert voc07([], [record], classes=1)['VOC07_mAP50'] == 0
    assert abs(voc07([prediction], [record], classes=2)['VOC07_mAP50']-50) < 1e-8
    return dict(state='passed', perfect_prediction_AP50=100., empty_prediction_AP50=0.)
