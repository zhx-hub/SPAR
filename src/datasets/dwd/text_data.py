"""Persistent source-text IDs and recovery reused from the original notebook.

Snapshot of the notebook's geometry-preserving transforms. The only dataset
change is subclassing native RTDETRDataset (square stretch) instead of YOLODataset.
No original images, labels or split lists are rewritten.
"""
import hashlib
import random
from collections.abc import Mapping
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.data.augment import (
    Albumentations, Compose, CopyPaste, CutMix, Format, LetterBox, MixUp,
    Mosaic, RandomFlip, RandomHSV, RandomPerspective,
)
from ultralytics.utils import LOGGER
from ultralytics.utils.instance import Instances
from ultralytics.utils.ops import segment2box
META_KEYS = ("text_idx", "domain_idx", "source_uid", "spatial_flip")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

def xywh_iou(a, b):
    """IoU between two normalized xywh boxes."""
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)

    x1 = max(ax - aw / 2, bx - bw / 2)
    y1 = max(ay - ah / 2, by - bh / 2)
    x2 = min(ax + aw / 2, bx + bw / 2)
    y2 = min(ay + ah / 2, by + bh / 2)

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter

    return inter / max(union, 1e-9)


def _meta_array(labels, key, width=None):
    """Return one per-instance metadata array and validate its length."""
    if key not in labels:
        raise KeyError(f"Missing per-instance metadata '{key}'.")
    value = np.asarray(labels[key])
    n = len(labels["instances"])
    if len(value) != n:
        raise ValueError(f"{key} length {len(value)} != instances length {n}.")
    if width is not None and value.shape != (n, width):
        raise ValueError(f"Expected {key} shape {(n, width)}, got {value.shape}.")
    return value


class TextTargetRegistry:
    """Map ORIGINAL YOLO GT rows to immutable CLIP text IDs before augmentation.

    The only geometry match happens here, on the original normalized YOLO boxes,
    before Mosaic/MixUp/RandomPerspective/LetterBox. After that, text/domain IDs
    are propagated by the same transform decisions as the GT instances.
    """

    def __init__(self, bank, min_iou=0.97):
        required = {"annotation_index", "embeddings"}
        missing = sorted(required - set(bank))
        if missing:
            raise KeyError(f"Text bank missing required keys: {missing}")

        self.records = {
            str(Path(path).resolve()): record
            for path, record in bank["annotation_index"].items()
        }
        self.source_to_id = {path: i for i, path in enumerate(sorted(self.records))}

        self.vocab = sorted(bank["embeddings"])
        self.text_to_id = {text: i for i, text in enumerate(self.vocab)}
        self.table = F.normalize(
            torch.stack([bank["embeddings"][text].float() for text in self.vocab]),
            dim=1,
        )
        self.min_iou = float(min_iou)

    def encode_keys(self, keys):
        ids = []
        for key in keys:
            if key not in self.text_to_id:
                raise KeyError(f"Text key is absent from bank embeddings: {key!r}")
            ids.append(self.text_to_id[key])
        return ids

    def targets_for_original_gt(self, image_path, classes, boxes):
        """Return text_idx[N,3], domain_idx[N,2], source_uid[N] for raw GT."""
        image_path = str(Path(image_path).resolve())
        if image_path not in self.records:
            raise KeyError(f"Image not found in text bank annotation_index: {image_path}")

        classes = np.asarray(classes).reshape(-1).astype(np.int64, copy=False)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        n = len(boxes)
        if len(classes) != n:
            raise ValueError("Raw YOLO classes and boxes have different lengths.")

        record = self.records[image_path]
        raw_instances = record.get("instances", {})
        ref_instances = list(raw_instances.values()) if isinstance(raw_instances, Mapping) else list(raw_instances)
        if len(ref_instances) != n:
            raise RuntimeError(
                f"Original GT/JSON count mismatch for {image_path}: YOLO={n}, JSON={len(ref_instances)}. "
                "Scheme 3 requires the JSON instance set to describe the same raw YOLO annotations."
            )

        domain_keys = record.get("domain_text_keys")
        if not isinstance(domain_keys, Mapping):
            raise KeyError(f"Missing domain_text_keys for {image_path}")
        domain_pair = np.asarray(
            self.encode_keys([domain_keys["prompt"], domain_keys["illumination"]]),
            dtype=np.int64,
        )

        text_idx = np.full((n, 3), -1, dtype=np.int64)
        domain_idx = np.repeat(domain_pair[None, :], n, axis=0)
        source_uid = np.full((n,), self.source_to_id[image_path], dtype=np.int64)

        used = set()
        for gi in range(n):
            candidates = []
            for ri, instance in enumerate(ref_instances):
                if ri in used:
                    continue
                if int(instance["class_id"]) != int(classes[gi]):
                    continue
                iou = xywh_iou(boxes[gi], instance["bbox"])
                candidates.append((iou, ri))

            candidates.sort(reverse=True)
            best_iou = candidates[0][0] if candidates else 0.0
            if not candidates or best_iou < self.min_iou:
                raise RuntimeError(
                    f"Cannot align ORIGINAL YOLO GT with JSON for {image_path}; "
                    f"gt_row={gi}, class={int(classes[gi])}, best IoU={best_iou:.4f}. "
                    "This check occurs before augmentation, so inspect the raw YOLO/JSON annotations."
                )
            if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 1e-4:
                raise RuntimeError(
                    f"Ambiguous original GT-to-JSON alignment for {image_path}; gt_row={gi}."
                )

            ri = candidates[0][1]
            used.add(ri)
            text_keys = ref_instances[ri]["text_keys"]
            text_idx[gi] = np.asarray(
                self.encode_keys([
                    text_keys["structure"],
                    text_keys["appearance"],
                    text_keys["pose"],
                ]),
                dtype=np.int64,
            )

        if (text_idx < 0).any():
            raise RuntimeError(f"Incomplete original text target assignment for {image_path}")
        return text_idx, domain_idx, source_uid


class TextMosaic(Mosaic):
    """Mosaic that concatenates and filters text/domain IDs exactly like GT boxes."""

    def _cat_labels(self, mosaic_labels):
        if not mosaic_labels:
            return {}
        cls, instances = [], []
        meta = {k: [] for k in META_KEYS}
        imgsz = self.imgsz * 2
        for labels in mosaic_labels:
            cls.append(labels["cls"])
            instances.append(labels["instances"])
            meta["text_idx"].append(_meta_array(labels, "text_idx", 3))
            meta["domain_idx"].append(_meta_array(labels, "domain_idx", 2))
            meta["source_uid"].append(_meta_array(labels, "source_uid"))
            meta["spatial_flip"].append(_meta_array(labels, "spatial_flip"))

        final_labels = {
            "im_file": mosaic_labels[0]["im_file"],
            "ori_shape": mosaic_labels[0]["ori_shape"],
            "resized_shape": (imgsz, imgsz),
            "cls": np.concatenate(cls, 0),
            "instances": Instances.concatenate(instances, axis=0),
            "text_idx": np.concatenate(meta["text_idx"], axis=0),
            "domain_idx": np.concatenate(meta["domain_idx"], axis=0),
            "source_uid": np.concatenate(meta["source_uid"], axis=0),
            "spatial_flip": np.concatenate(meta["spatial_flip"], axis=0),
        }
        final_labels["instances"].clip(imgsz, imgsz, preserve_obb=self.preserve_obb)
        good = final_labels["instances"].remove_zero_area_boxes()
        final_labels["cls"] = final_labels["cls"][good]
        for key in META_KEYS:
            final_labels[key] = final_labels[key][good]
        if "texts" in mosaic_labels[0]:
            final_labels["texts"] = mosaic_labels[0]["texts"]
        return final_labels


class TextMixUp(MixUp):
    """MixUp that concatenates immutable instance IDs with the mixed GT rows."""

    def apply_instances(self, labels, params=None):
        labels2 = labels["mix_labels"][0]
        base = {k: _meta_array(labels, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                for k in META_KEYS}
        other = {k: _meta_array(labels2, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                 for k in META_KEYS}
        labels = super().apply_instances(labels, params)
        for key in META_KEYS:
            labels[key] = np.concatenate([base[key], other[key]], axis=0)
        return labels


class TextCutMix(CutMix):
    """CutMix that appends metadata for exactly the selected donor instances."""

    def apply_instances(self, labels, params=None):
        if params.get("skip"):
            return labels
        labels2 = labels["mix_labels"][0]
        base = {k: _meta_array(labels, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                for k in META_KEYS}
        donor = {k: _meta_array(labels2, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                 for k in META_KEYS}

        w, h = params["w"], params["h"]
        area = params["area"]
        indexes2 = params["indexes2"]
        instances2 = labels2["instances"][indexes2]
        instances2.convert_bbox("xyxy")
        instances2.denormalize(w, h)

        x1, y1, x2, y2 = area.astype(np.int32)
        instances2.add_padding(-x1, -y1)
        instances2.clip(x2 - x1, y2 - y1, preserve_obb=self.preserve_obb)
        if self.preserve_obb:
            keep = instances2.remove_zero_area_boxes()
            indexes2 = indexes2[keep]
        instances2.add_padding(x1, y1)

        labels["cls"] = np.concatenate([labels["cls"], labels2["cls"][indexes2]], axis=0)
        labels["instances"] = Instances.concatenate([labels["instances"], instances2], axis=0)
        for key in META_KEYS:
            labels[key] = np.concatenate([base[key], donor[key][indexes2]], axis=0)
        return labels


class TextRandomPerspective(RandomPerspective):
    """RandomPerspective that applies the exact box candidate mask to text/domain IDs."""

    def apply_instances(self, labels, params=None):
        cls = labels["cls"]
        meta = {k: _meta_array(labels, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                for k in META_KEYS}
        instances = labels.pop("instances")
        instances.convert_bbox(format="xyxy")
        instances.denormalize(*params["orig_shape"][::-1])

        M = params["M"]
        scale = params["scale"]
        bboxes = self.apply_bboxes(instances.bboxes, M)
        segments = instances.segments
        keypoints = instances.keypoints
        if len(segments):
            bboxes, segments = self.apply_segments(segments, M, params["size"])
        if keypoints is not None:
            keypoints = self.apply_keypoints(keypoints, M, params["size"])
        new_instances = Instances(bboxes, segments, keypoints, bbox_format="xyxy", normalized=False)
        new_instances.clip(*params["size"], preserve_obb=self.preserve_obb)

        instances.scale(scale_w=scale, scale_h=scale, bbox_only=True)
        keep = self.box_candidates(
            box1=instances.bboxes.T,
            box2=new_instances.bboxes.T,
            area_thr=0.01 if len(segments) else 0.10,
        )
        labels["instances"] = new_instances[keep]
        labels["cls"] = cls[keep]
        for key in META_KEYS:
            labels[key] = meta[key][keep]
        return labels


class TextCopyPaste(CopyPaste):
    """CopyPaste that duplicates/copies IDs for exactly the pasted objects."""

    def apply_instances(self, labels, params=None):
        selected = np.asarray(params["selected"], dtype=np.int64)
        base = {k: _meta_array(labels, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                for k in META_KEYS}
        if self.mode == "mixup":
            labels2 = labels.get("mix_labels", [{}])[0]
            source = {k: _meta_array(labels2, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                      for k in META_KEYS}
        else:
            source = {k: v.copy() for k, v in base.items()}

        labels = super().apply_instances(labels, params)
        if len(selected):
            for key in META_KEYS:
                labels[key] = np.concatenate([base[key], source[key][selected]], axis=0)
        else:
            for key in META_KEYS:
                labels[key] = base[key]
        return labels


class TextAlbumentations(Albumentations):
    """Ultralytics Albumentations with the returned original `idx` applied to metadata too."""

    def __call__(self, labels):
        if self.transform is None or random.random() >= self.p:
            return labels
        im = labels["img"]
        if im.shape[2] not in {1, 3}:
            return labels

        if self.contains_spatial:
            cls = labels["cls"]
            meta = {
                k: _meta_array(labels, k, 3 if k == "text_idx" else 2 if k == "domain_idx" else None).copy()
                for k in META_KEYS
            }
            key = "semantic_mask" if labels.get("semantic_mask") is not None else "depth"
            mask = labels.get(key)
            instances = labels["instances"]
            instances.convert_bbox("xywh")
            instances.normalize(*im.shape[:2][::-1])
            segments, keypoints = instances.segments, instances.keypoints
            h, w = im.shape[:2]
            points = segments.reshape(-1, 2)
            if keypoints is not None:
                points = np.concatenate((points, keypoints[..., :2].reshape(-1, 2)))
            points = (points * (w, h)).astype(np.float32)
            annotation_points = len(points)
            if keypoints is not None:
                points = np.concatenate((points, np.array(((0, 0), (w, 0), (0, h)), dtype=np.float32)))

            new = self.transform(
                image=im,
                bboxes=instances.bboxes,
                class_labels=cls,
                idx=np.arange(len(cls)),
                keypoints=points,
                pidx=np.arange(len(points)),
                **({"topology": {}} if self.topology_transforms else {}),
                **({"mask": mask} if mask is not None else {}),
            )
            if (segments.size or keypoints is not None) and new.get("topology"):
                raise NotImplementedError("RandomGridShuffle cannot preserve polygon or keypoint topology")

            if mask is not None or len(new["class_labels"]) or not len(cls):
                h, w = new["image"].shape[:2]
                i = np.array(new["idx"], dtype=int)
                n = segments.size // 2
                lost = np.ones(len(points), bool)
                lost[np.array(new["pidx"], dtype=int)] = False
                moved = points.copy()
                moved[~lost] = np.array(new["keypoints"], dtype=np.float32)

                if n:
                    segment_lost = lost[:n].reshape(segments.shape[:2])
                    segment_points = moved[:n].reshape(segments.shape)
                    i = i[~segment_lost.all(1)[i]]
                    for segment, missing in zip(segment_points, segment_lost):
                        v = np.flatnonzero(~missing)
                        if len(v) and missing.any():
                            segment[missing] = segment[
                                v[np.searchsorted(v, np.flatnonzero(missing)).clip(0, len(v) - 1)]
                            ]
                    moved[:n] = segment_points.reshape(-1, 2)

                if keypoints is not None:
                    xy = moved[n:annotation_points].reshape(*keypoints.shape[:2], 2)[i]
                    out = ((xy < 0) | (xy > (w, h))).any(-1, keepdims=True)
                    gone = lost[n:annotation_points].reshape(*keypoints.shape[:2], 1)[i] | out
                    keypoints = np.concatenate((xy.clip(0, (w, h)), np.where(gone, 0, keypoints[i][..., 2:])), -1)
                    anchors = moved[annotation_points:]
                    a, b = anchors[1] - anchors[0], anchors[2] - anchors[0]
                    reflected = not lost[annotation_points:].any() and a[0] * b[1] - a[1] * b[0] < 0
                    if self.flip_idx and reflected:
                        keypoints = np.ascontiguousarray(keypoints[:, self.flip_idx])

                if n:
                    segments = moved[:n].reshape(segments.shape)[i]
                    bboxes = np.array([segment2box(seg, w, h) for seg in segments], np.float32).reshape(-1, 4)
                    segments[..., 0] = segments[..., 0].clip(bboxes[:, 0:1], bboxes[:, 2:3])
                    segments[..., 1] = segments[..., 1].clip(bboxes[:, 1:2], bboxes[:, 3:4])
                    instances = Instances(bboxes, segments, keypoints, bbox_format="xyxy", normalized=False)
                    instances.normalize(w, h)
                else:
                    if keypoints is not None:
                        keypoints[..., 0] /= w
                        keypoints[..., 1] /= h
                    instances.update(np.array(new["bboxes"], dtype=np.float32).reshape(-1, 4), keypoints=keypoints)

                labels["img"] = new["image"]
                labels["cls"] = cls[i].reshape(-1, 1)
                labels["instances"] = instances
                for meta_key in META_KEYS:
                    labels[meta_key] = meta[meta_key][i]
                if mask is not None:
                    labels[key] = new["mask"]
        else:
            labels["img"] = self.transform(image=labels["img"])["image"]
        return labels


class SpatialTrackedFlip(RandomFlip):
    """Preserve native pixels/RNG while recording the GT-relative part orientation."""
    def apply_instances(self, labels, params=None):
        labels = super().apply_instances(labels, params)
        if params["flip"]:
            bit = 1 if params["direction"] == "horizontal" else 2
            labels["spatial_flip"] = _meta_array(labels, "spatial_flip") ^ bit
        return labels


class TextFormat(Format):
    """Format YOLO targets and convert propagated metadata to torch.long tensors."""

    def apply_instances(self, labels, params=None):
        labels = super().apply_instances(labels, params)
        labels["cls"] = labels["cls"].reshape(-1, 1)
        n = len(labels["bboxes"])
        expected = {"text_idx": 3, "domain_idx": 2, "source_uid": None, "spatial_flip": None}
        for key, width in expected.items():
            value = np.asarray(labels[key])
            if len(value) != n:
                raise ValueError(f"After augmentation {key} length {len(value)} != bboxes length {n}.")
            if width is not None and value.shape != (n, width):
                raise ValueError(f"After augmentation expected {key} shape {(n, width)}, got {value.shape}.")
            labels[key] = torch.as_tensor(value, dtype=torch.long)
        return labels


def text_v8_transforms(dataset, imgsz, hyp):
    """Ultralytics 8.4.153 v8_transforms with metadata-aware geometry transforms."""
    mosaic = TextMosaic(dataset, imgsz=imgsz, p=hyp.mosaic)
    affine = TextRandomPerspective(
        degrees=hyp.degrees,
        translate=hyp.translate,
        scale=hyp.scale,
        shear=hyp.shear,
        perspective=hyp.perspective,
        size=(imgsz, imgsz),
        preserve_obb=getattr(dataset, "use_obb", False),
    )
    pre_transform = Compose([mosaic, affine])
    if hyp.copy_paste_mode == "flip":
        pre_transform.insert(1, TextCopyPaste(dataset, p=hyp.copy_paste, mode=hyp.copy_paste_mode))
    else:
        pre_transform.append(
            TextCopyPaste(
                dataset,
                pre_transform=Compose([TextMosaic(dataset, imgsz=imgsz, p=hyp.mosaic), affine]),
                p=hyp.copy_paste,
                mode=hyp.copy_paste_mode,
            )
        )

    flip_idx = dataset.data.get("flip_idx", [])
    if getattr(dataset, "use_keypoints", False):
        kpt_shape = dataset.data.get("kpt_shape", None)
        if len(flip_idx) == 0 and (hyp.fliplr > 0.0 or hyp.flipud > 0.0):
            hyp.fliplr = hyp.flipud = 0.0
            LOGGER.warning("No flip_idx in data.yaml; disabling flips for keypoint training.")
        elif flip_idx and len(flip_idx) != kpt_shape[0]:
            raise ValueError(f"data.yaml flip_idx length {len(flip_idx)} != kpt_shape[0]={kpt_shape[0]}")

    return Compose([
        pre_transform,
        TextMixUp(dataset, pre_transform=pre_transform, p=hyp.mixup),
        TextCutMix(dataset, pre_transform=pre_transform, p=hyp.cutmix),
        TextAlbumentations(p=1.0, transforms=getattr(hyp, "augmentations", None), flip_idx=flip_idx),
        RandomHSV(hgain=hyp.hsv_h, sgain=hyp.hsv_s, vgain=hyp.hsv_v),
        SpatialTrackedFlip(direction="vertical", p=hyp.flipud, flip_idx=flip_idx),
        SpatialTrackedFlip(direction="horizontal", p=hyp.fliplr, flip_idx=flip_idx),
    ])


class TextAwareRTDETRDataset(RTDETRDataset):
    """Detection dataset that permanently binds CLIP target IDs before augmentation."""

    format_class = TextFormat

    def __init__(self, *args, text_bank=None, task="detect", **kwargs):
        if task != "detect":
            raise ValueError("This Scheme-3 adapter is intentionally restricted to task='detect'.")
        if text_bank is None:
            raise ValueError("TextAwareYOLODataset requires the full text bank.")
        self.text_registry = TextTargetRegistry(text_bank)
        super().__init__(*args, task=task, **kwargs)

        # One-time RAW YOLO <-> JSON audit and ID attachment. This is done after
        # BaseDataset class filtering and before the first augmented __getitem__.
        for label in self.labels:
            text_idx, domain_idx, source_uid = self.text_registry.targets_for_original_gt(
                label["im_file"], label["cls"], label["bboxes"]
            )
            label["text_idx"] = text_idx
            label["domain_idx"] = domain_idx
            label["source_uid"] = source_uid
            label["spatial_flip"] = np.zeros(len(source_uid), dtype=np.int64)

    def update_labels_info(self, label):
        label = super().update_labels_info(label)
        _meta_array(label, "text_idx", 3)
        _meta_array(label, "domain_idx", 2)
        _meta_array(label, "source_uid")
        return label

    def build_transforms(self, hyp=None):
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            hyp.cutmix = hyp.cutmix if self.augment and not self.rect else 0.0
            transforms = text_v8_transforms(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)])
        transforms.append(
            self.format_class(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=hyp.bgr if self.augment else 0.0,
            )
        )
        return transforms

    @staticmethod
    def collate_fn(batch):
        new_batch = {}
        batch = [dict(sorted(b.items())) for b in batch]
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))
        concat_keys = {
            "masks", "keypoints", "bboxes", "cls", "segments", "obb",
            "text_idx", "domain_idx", "source_uid", "spatial_flip",
        }
        for i, key in enumerate(keys):
            value = values[i]
            if key in {"img", "text_feats", "semantic_mask", "sem_masks", "depth"}:
                value = torch.stack(value, 0)
            elif key == "visuals":
                value = torch.nn.utils.rnn.pad_sequence(value, batch_first=True)
            if key in concat_keys:
                value = torch.cat(value, 0)
            new_batch[key] = value
        if "batch_idx" in new_batch:
            new_batch["batch_idx"] = list(new_batch["batch_idx"])
            for i in range(len(new_batch["batch_idx"])):
                new_batch["batch_idx"][i] += i
            new_batch["batch_idx"] = torch.cat(new_batch["batch_idx"], 0)
        return new_batch


def normalized_name(value):
    return " ".join(str(value).strip().casefold().replace("_", " ").split())


def ordered_names(value):
    if isinstance(value, Mapping):
        indexed = {int(k): str(v).strip() for k, v in value.items()}
        if set(indexed) != set(range(len(indexed))):
            raise ValueError("Class-name keys must be consecutive indices starting at 0.")
        names = [indexed[i] for i in range(len(indexed))]
    elif isinstance(value, (list, tuple)):
        names = [str(v).strip() for v in value]
    else:
        raise TypeError("names must be a list or index-to-name dictionary.")
    if not names or any(not n for n in names):
        raise ValueError("Class names cannot be empty.")
    if len({normalized_name(n) for n in names}) != len(names):
        raise ValueError("Duplicate normalized class names.")
    return names


def summarize_bank(value):
    if isinstance(value, Mapping):
        return {str(k): (f"Tensor{tuple(v.shape)}" if isinstance(v, torch.Tensor)
                        else f"{type(v).__name__}" + (f"[{len(v)}]" if hasattr(v, "__len__") else ""))
                for k, v in value.items()}
    return type(value).__name__


def _prototype(value):
    if not isinstance(value, torch.Tensor):
        raise TypeError("Prototype entries must be torch tensors, not unknown objects.")
    value = value.detach().float()
    if value.ndim not in {1, 2} or not value.numel():
        raise ValueError("Each class needs a vector [D] or prompt vectors [K,D].")
    if not torch.isfinite(value).all() or (value.norm(dim=-1) < 1e-8).any():
        raise ValueError("Nonfinite or zero text embeddings.")
    if value.ndim == 2:
        value = F.normalize(value, dim=-1).mean(dim=0)
    if value.norm() < 1e-8:
        raise ValueError("Prompt embedding average is zero.")
    return F.normalize(value, dim=-1)


def load_bank(path, dataset_names, prototypes_key="class_prototypes", names_key="class_names"):
    """Do not infer a tensor row's class from its position in an unnamed bank."""
    path = Path(str(path).strip()).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Text bank not found: {path}")
    try:
        bank = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError("Cannot safely load this bank. Use a tensor/basic-dictionary bank; "
                           "do not disable weights_only for an untrusted file.") from exc
    if not isinstance(bank, Mapping) or prototypes_key not in bank:
        raise ValueError(f"Expected '{prototypes_key}'. Actual bank: {summarize_bank(bank)}. "
                         "Use explicit --prototypes-key/--names-key or rebuild with --stage build-bank. "
                         "Unknown embeddings layouts are not silently interpreted.")
    raw = bank[prototypes_key]
    if isinstance(raw, Mapping):
        source_names = ordered_names(list(raw))
        vectors = [_prototype(v) for v in raw.values()]
    elif isinstance(raw, torch.Tensor):
        if names_key not in bank:
            raise ValueError(f"Tensor bank requires '{names_key}' to establish row meanings.")
        source_names = ordered_names(bank[names_key])
        if raw.ndim not in {2, 3} or len(raw) != len(source_names):
            raise ValueError("Expected [C,D] or [C,K,D] with C matching class_names.")
        vectors = [_prototype(v) for v in raw]
    else:
        raise TypeError("class_prototypes must be a tensor or class-name-to-tensor map.")
    sizes = {v.numel() for v in vectors}
    if len(sizes) != 1:
        raise ValueError("All class embeddings must have the same dimension.")
    source = {normalized_name(n): v for n, v in zip(source_names, vectors)}
    wanted = ordered_names(dataset_names)
    missing = [n for n in wanted if normalized_name(n) not in source]
    if missing:
        raise ValueError(f"Missing YAML classes in text bank: {missing}; available: {source_names}")
    prototypes = torch.stack([source[normalized_name(n)] for n in wanted]).contiguous()
    return prototypes, wanted, bank


def clean_path(value):
    return Path(str(value).strip()).expanduser().resolve()


def read_train_list(path):
    path = clean_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"train-list does not exist: {path}")
    paths = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw).expanduser()
        if not p.is_absolute():
            raise ValueError(f"train-list line {line_number}: expected an absolute image path, got {raw}")
        p = p.resolve()
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Invalid image on train-list line {line_number}: {p}")
        paths.append(str(p))
    if not paths:
        raise ValueError("The training list is empty.")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate images in train-list. Resolve them explicitly.")
    return paths


def image_digest(paths):
    return hashlib.sha256(("\n".join(sorted(paths)) + "\n").encode()).hexdigest()


def recover_visual_backbone(model, foundation, coefficient, bn_transport="wasserstein", parameters=True):
    """Restore shared visual weights; preserve the entire source detection head.

    BN moments follow a diagonal-Gaussian Wasserstein path: means and standard
    deviations interpolate linearly, then standard deviations are squared.
    This is a parameter-space prior, not an estimate using target images.
    """
    if not 0 <= coefficient <= 1 or bn_transport not in {"wasserstein", "linear", "source"}:
        raise ValueError("Invalid backbone recovery coefficient or BN transport.")
    if coefficient == 0:
        return 0
    prefix = f"model.{len(model.model) - 1}."
    reference = foundation.state_dict()
    changed = 0
    with torch.no_grad():
        for key, tensor in model.state_dict().items():
            if key.startswith(prefix) or not tensor.is_floating_point():
                continue
            moment = key.endswith(("running_mean", "running_var"))
            if moment and bn_transport == "source" or not moment and not parameters:
                continue
            if key not in reference or reference[key].shape != tensor.shape:
                raise ValueError(f"Foundation/source backbone mismatch: {key}")
            source_value, prior_value = tensor.float(), reference[key].to(tensor.device).float()
            if key.endswith("running_var") and bn_transport == "wasserstein":
                value = ((1 - coefficient) * source_value.clamp_min(0).sqrt()
                         + coefficient * prior_value.clamp_min(0).sqrt()).square()
            else:
                value = (1 - coefficient) * source_value + coefficient * prior_value
            tensor.copy_(value)
            changed += 1
    return changed


def export_recovered_checkpoint(source, foundation, coefficient, destination, bn_transport="wasserstein", parameters=True):
    """Export a standard RT-DETR model with recovered visual weights and source head."""
    source, foundation, destination = clean_path(source), clean_path(foundation), clean_path(destination)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    prior_checkpoint = torch.load(foundation, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema") or checkpoint["model"]
    prior_model = prior_checkpoint.get("ema") or prior_checkpoint["model"]
    head_prefix = f"model.{len(model.model) - 1}."
    before = {key: value.clone() for key, value in model.state_dict().items() if key.startswith(head_prefix)}
    changed = recover_visual_backbone(model, prior_model, coefficient, bn_transport, parameters)
    if not all(torch.equal(model.state_dict()[key], value) for key, value in before.items()):
        raise RuntimeError("Visual recovery unexpectedly changed the source detection head.")
    checkpoint.update(optimizer=None, scaler=None, epoch=-1)
    checkpoint["visual_prior_recovery"] = {
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "foundation": str(foundation), "foundation_sha256": hashlib.sha256(foundation.read_bytes()).hexdigest(),
        "coefficient": coefficient, "bn_transport": bn_transport, "parameters": parameters,
        "changed_tensors": changed, "detection_head_unchanged": True,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(destination)
    return str(destination)
