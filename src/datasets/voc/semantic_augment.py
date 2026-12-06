"""Training-only geometry changes; original source files remain read-only."""
import torch
from torch.nn import functional as F

def zoom_out_sources(batch,probability=0.,minimum=.15,maximum=.6,epoch=0):
    if probability==0:return batch
    image=batch['img'];B,C,H,W=image.shape
    if H % 32 or W % 32:raise ValueError('Source zoom requires a stride32-aligned canvas.')
    result=dict(batch);output=image.clone();boxes=batch['bboxes'].clone()
    scale=image.new_ones(B);offset=image.new_zeros(B,2)
    choose=torch.rand(B,device=image.device)<probability
    progress=min(1.,(epoch+1)/3)
    lower=maximum-(maximum-minimum)*progress
    factors=torch.empty(B,device=image.device).uniform_(lower,maximum)
    for i in torch.where(choose)[0].tolist():
        new_w=max(1,round(float(factors[i])*W));new_h=max(1,round(float(factors[i])*H))
        sx,sy=new_w/W,new_h/H
        left=int(torch.randint(W-new_w+1,(),device=image.device))
        top=int(torch.randint(H-new_h+1,(),device=image.device))
        small=F.interpolate(image[i:i+1],size=(new_h,new_w),mode='bilinear',align_corners=False,antialias=True)
        output[i].fill_(114/255)
        output[i,:,top:top+new_h,left:left+new_w]=small[0]
        scale[i]=sx;offset[i]=image.new_tensor([left/W,top/H])
        # Height/width rounding can produce slightly different exact scales.
        selected=batch['batch_idx'].long()==i
        boxes[selected,0]=boxes[selected,0]*sx+left/W
        boxes[selected,1]=boxes[selected,1]*sy+top/H
        boxes[selected,2]*=sx
        boxes[selected,3]*=sy
    index=batch['batch_idx'].long()
    result.update(img=output,bboxes=boxes,source_scale=scale)
    return result
