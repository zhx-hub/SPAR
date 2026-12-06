# RT-DETR-L

Training and evaluation on Goodwill, DWD, and VOC.

This package collects the code, pretrained inputs, source-only teacher caches,
annotation/split snapshots, and **three specifically requested recovered
checkpoints** from the existing experiments. It runs without importing code
from the parent experiment directories. Dataset images remain external.

## Included checkpoint results

Primary accuracy is **VOC2007 11-point mAP50 (%)**, not COCO AP50.
These scores come from the original full-dataset evaluations.

| Benchmark | Checkpoint | VOC07 mAP50 | COCO AP50:95 |
|---|---|---:|---:|
| Goodwill-B | `checkpoints/goodwill_best_82.49.pt` | 82.492803 | 74.420381 |
| DWD, four-target mean | `checkpoints/dwd_best_46.06.pt` | 46.055961 | 26.932927 |
| VOC → Artistic, three-target mean | `checkpoints/voc_best_55.75.pt` | 55.749171 | 33.686626 |

## Install

```bash
python -m pip install -r requirements.txt
```

## Datasets

Set the roots in `configs/paths.yaml`:

```yaml
goodwill: ../goodwill
dwd: ../dwd
voc: ../voc
```

Paths are relative to the configuration file. VOC uses `source/` and `artistic/`
inside its root. Dataset images are not copied into the code package.

```bash
python run.py prepare --dataset all
```

## Train

```bash
python run.py train --dataset goodwill --device 2
python run.py train --dataset dwd --device 2
python run.py train --dataset voc --device 2
```

Training settings are in `configs/recipes/`. Checkpoint inputs are in
`configs/checkpoints.yaml`. Selected models and recovered models are saved under
`outputs/training/`.

## Evaluate

```bash
python run.py evaluate --dataset goodwill --device 2
python run.py evaluate --dataset dwd --device 2
python run.py evaluate --dataset voc --device 2
```

| Dataset | Evaluation checkpoint |
|---|---|
| Goodwill | `checkpoints/goodwill_best_82.49.pt` |
| DWD | `checkpoints/dwd_best_46.06.pt` |
| VOC | `checkpoints/voc_best_55.75.pt` |

These are inference-only FP16 exports, approximately 63.3 MiB each. Original
checkpoint files remain unchanged. FP16 conversion rounds FP32 weights; the
filename scores refer to the original evaluations.

## GitHub

Install Git LFS before cloning, then run `git lfs pull` to download the `*.pt`
files. Dataset links, caches, and training outputs are excluded by `.gitignore`.

The bundled Ultralytics source is covered by `LICENSE` (AGPL-3.0).
