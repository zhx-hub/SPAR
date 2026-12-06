import numpy as np
from spar.common import digest
PROTOCOL = 'VOC2007 11-point AP50; original-pixel inclusive boxes; IoU>0.5; max100 detections'
def evaluate_voc(predictions, ground_truth):
    categories=sorted(c['id'] for c in ground_truth['categories'])
    images={im['id'] for im in ground_truth['images']}
    assert all(p['image_id'] in images for p in predictions)
    assert all(p['category_id'] in categories for p in predictions)
    assert all(not a.get('iscrowd',0) for a in ground_truth['annotations']), 'Goodwill VOC expects non-difficult objects'
    by_class={c:{} for c in categories}
    for ann in ground_truth['annotations']:
        x,y,w,h=ann['bbox']
        by_class[ann['category_id']].setdefault(ann['image_id'],[]).append([x+1,y+1,x+w+1,y+h+1])
    detections={c:[] for c in categories}
    for pred in predictions:detections[pred['category_id']].append(pred)
    ap07=[];ap_all=[];counts=[]
    for category in categories:
        ground={image:np.asarray(boxes,dtype=np.float64).reshape(-1,4) for image,boxes in by_class[category].items()}
        total=sum(len(boxes) for boxes in ground.values());counts.append(total)
        if not total:
            ap07.append(None);ap_all.append(None);continue
        matched={image:np.zeros(len(boxes),dtype=bool) for image,boxes in ground.items()}
        rows=sorted(detections[category],key=lambda p:-p['score'])
        tp=np.zeros(len(rows));fp=np.zeros(len(rows))
        for i,pred in enumerate(rows):
            truth=ground.get(pred['image_id'])
            if truth is None:
                fp[i]=1.;continue
            x,y,w,h=pred['bbox'];box=np.array([x+1,y+1,x+w+1,y+h+1])
            size=np.maximum(np.minimum(box[2:],truth[:,2:])-np.maximum(box[:2],truth[:,:2])+1,0.)
            intersection=size.prod(axis=1)
            union=(box[2:]-box[:2]+1).prod()+(truth[:,2:]-truth[:,:2]+1).prod(axis=1)-intersection
            overlap=intersection/np.maximum(union,np.finfo(float).eps)
            j=int(overlap.argmax())
            if overlap[j]>.5 and not matched[pred['image_id']][j]:
                tp[i]=1.;matched[pred['image_id']][j]=True
            else:fp[i]=1.
        recall=tp.cumsum()/total
        precision=tp.cumsum()/np.maximum(tp.cumsum()+fp.cumsum(),np.finfo(float).eps)
        ap07.append(100*sum(float(precision[recall>=t].max()) if np.any(recall>=t) else 0.
                           for t in np.arange(0.,1.1,.1))/11)
        mr=np.r_[0.,recall,1.];mp=np.r_[0.,precision,0.]
        mp=np.maximum.accumulate(mp[::-1])[::-1]
        at=np.where(mr[1:]!=mr[:-1])[0]
        ap_all.append(float(100*np.sum((mr[at+1]-mr[at])*mp[at+1])))
    valid07=[v for v in ap07 if v is not None];valid_all=[v for v in ap_all if v is not None]
    assert valid07,'No annotated Goodwill classes for VOC evaluation'
    return dict(VOC07_mAP50=float(np.mean(valid07)),VOC_allpoint_mAP50=float(np.mean(valid_all)),
        VOC07_per_class_AP50=ap07,VOC_allpoint_per_class_AP50=ap_all,
        VOC_category_ids=categories,VOC_ground_truth_counts=counts,VOC_protocol=PROTOCOL,
        VOC_evaluator_sha256=digest(__file__))
