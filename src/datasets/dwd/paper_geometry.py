"""DWD aspect-preserving short800/max1333 resizing in Stage2 and evaluation (Stage1 was640-trained)."""
import math
import cv2
import numpy as np
import torch
from ultralytics.data.augment import Compose, Format, LetterBox, RandomHSV, RandomPerspective, RandomFlip
from ultralytics.models.rtdetr.val import RTDETRDataset
from text_data import TextAwareRTDETRDataset, TextFormat, TextRandomPerspective, SpatialTrackedFlip, TextAlbumentations

SHORT_SIDE,MAX_LONG_SIDE,STRIDE=800,1333,32
CANVAS=(768,1344)  # H,W for1280x720 Daytime-Sunny originals.
GEOMETRY='Aspect-preserving short800/max1333; per-batch stride32 padding; Stage2 and evaluation; initialization trained640'


def resized_shape(h,w):
    ratio=min(SHORT_SIDE/min(h,w),MAX_LONG_SIDE/max(h,w))
    return round(h*ratio),round(w*ratio),ratio


class PaperLetterBox(LetterBox):
    def get_params(self,labels):
        h,w=labels['img'].shape[:2]
        nh,nw,ratio=resized_shape(h,w)
        shape=tuple(labels.pop('rect_shape',(math.ceil(nh/32)*32,math.ceil(nw/32)*32)))
        dh,dw=shape[0]-nh,shape[1]-nw
        assert min(dh,dw)>=0
        # Right/bottom padding preserves the original image origin, as in MMDet.
        return dict(orig_shape=(h,w),new_shape=shape,ratio=(ratio,ratio),
            new_unpad=(nw,nh),top=0,bottom=dh,left=0,right=dw)


def collate_padded(batch):
    height=max(b['img'].shape[1] for b in batch)
    width=max(b['img'].shape[2] for b in batch)
    copied=[]
    for item in batch:
        b=dict(item);_,h,w=b['img'].shape
        b['img']=torch.nn.functional.pad(b['img'],(0,width-w,0,height-h),value=114)
        b['bboxes']=b['bboxes']*b['bboxes'].new_tensor([w/width,h/height,w/width,h/height])
        b['resized_shape']=(height,width)
        copied.append(b)
    return TextAwareRTDETRDataset.collate_fn(copied)


class PaperGeometry:
    collate_fn=staticmethod(collate_padded)

    def set_rectangle(self):
        shapes=np.asarray([label['shape'] for label in self.labels])
        order=np.argsort(shapes[:,0]/shapes[:,1],kind='stable')
        self.im_files=[self.im_files[i] for i in order]
        self.labels=[self.labels[i] for i in order]
        shapes=shapes[order]
        for label in self.labels:label.pop('shape',None)
        self.batch=np.arange(self.ni)//self.batch_size
        resized=np.asarray([resized_shape(h,w)[:2] for h,w in shapes])
        self.batch_shapes=np.asarray([np.ceil(resized[self.batch==i].max(0)/32).astype(int)*32
            for i in range(self.batch[-1]+1)])

    def load_image(self,i,*args,**kwargs):
        image=cv2.imread(self.im_files[i])
        if image is None:raise FileNotFoundError(self.im_files[i])
        return image,image.shape[:2],image.shape[:2]

    def build_transforms(self,hyp=None):
        transforms=[PaperLetterBox()]
        text_aware=isinstance(self,TextAwareRTDETRDataset)
        if self.augment:
            affine=TextRandomPerspective if text_aware else RandomPerspective
            flip=SpatialTrackedFlip if text_aware else RandomFlip
            transforms.append(affine(degrees=hyp.degrees,translate=hyp.translate,scale=hyp.scale,
                shear=hyp.shear,perspective=hyp.perspective,size=None,preserve_obb=False))
            if text_aware:
                transforms.append(TextAlbumentations(p=1.,transforms=getattr(hyp,'augmentations',None),flip_idx=[]))
            transforms.extend([RandomHSV(hgain=hyp.hsv_h,sgain=hyp.hsv_s,vgain=hyp.hsv_v),
                flip(direction='horizontal',p=hyp.fliplr)])
        formatter=TextFormat if text_aware else Format
        transforms.append(formatter(bbox_format='xywh',normalize=True,batch_idx=True,
            return_mask=False,return_keypoint=False,return_obb=False,
            mask_ratio=hyp.mask_ratio,mask_overlap=hyp.overlap_mask,bgr=0.))
        return Compose(transforms)


class PaperRTDETRDataset(PaperGeometry,RTDETRDataset):pass
class PaperTextRTDETRDataset(PaperGeometry,TextAwareRTDETRDataset):pass


class AspectGroupSampler(torch.utils.data.Sampler):
    """Shuffle complete aspect-sorted batches, preserving every source image."""
    def __init__(self,dataset,batch,seed=0):
        self.dataset,self.batch,self.seed,self.epoch=dataset,batch,seed,0
    def __len__(self):return len(self.dataset)
    def __iter__(self):
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        self.epoch+=1
        n=len(self.dataset);full=n//self.batch
        indices=[]
        for group in torch.randperm(full,generator=generator).tolist():
            indices.extend(group*self.batch+i for i in torch.randperm(self.batch,generator=generator).tolist())
        indices.extend(range(full*self.batch,n))
        return iter(indices)


class GeometryLoaderMixin:
    def get_dataloader(self,dataset_path,batch_size=16,rank=-1,mode='train'):
        assert rank in {-1,0},'Single physical GPU2 only.'
        dataset=self.build_dataset(dataset_path,mode,batch_size)
        sampler=AspectGroupSampler(dataset,batch_size,self.args.seed) if mode=='train' else None
        return torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=False,
            sampler=sampler,num_workers=self.args.workers,pin_memory=True,
            collate_fn=dataset.collate_fn,persistent_workers=self.args.workers>0)
