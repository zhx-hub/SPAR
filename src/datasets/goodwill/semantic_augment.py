"""Training-only geometry changes; original source files remain read-only."""
import torch
from torch.nn import functional as F

def zoom_out_sources(batch,probability=0.,minimum=.15,maximum=.6,epoch=0):
    if probability==0:return batch
    image=batch['img'];B,C,H,W=image.shape
    if H!=640 or W!=640:raise ValueError('Source zoom keeps a fixed 640x640 canvas.')
    result=dict(batch);output=image.clone();boxes=batch['bboxes'].clone()
    scale=image.new_ones(B);offset=image.new_zeros(B,2)
    choose=torch.rand(B,device=image.device)<probability
    progress=min(1.,(epoch+1)/3)
    lower=maximum-(maximum-minimum)*progress
    factors=torch.empty(B,device=image.device).uniform_(lower,maximum)
    for i in torch.where(choose)[0].tolist():
        side=max(1,round(float(factors[i])*W));s=side/W
        left=int(torch.randint(W-side+1,(),device=image.device))
        top=int(torch.randint(H-side+1,(),device=image.device))
        small=F.interpolate(image[i:i+1],size=(side,side),mode='bilinear',align_corners=False,antialias=True)
        output[i].fill_(114/255)
        output[i,:,top:top+side,left:left+side]=small[0]
        scale[i]=s;offset[i]=image.new_tensor([left/W,top/H])
    index=batch['batch_idx'].long()
    boxes[:,:2]=boxes[:,:2]*scale[index,None]+offset[index]
    boxes[:,2:]=boxes[:,2:]*scale[index,None]
    result.update(img=output,bboxes=boxes,source_scale=scale)
    return result
