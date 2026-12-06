"""Select one device and the bundled native library before importing Torch."""
import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
from .common import ROOT


class VOCHistoricalTrainer(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'ultralytics.engine.trainer':
            return importlib.util.spec_from_file_location(fullname, ROOT / 'vendor/overlays/voc_engine_trainer.py')
        return None


def configure(dataset, device='cpu'):
    if 'torch' in sys.modules:
        raise RuntimeError('Run each dataset in a fresh process before importing torch.')
    if ',' in device:
        raise ValueError('These historical recipes use one device per process.')
    cache = ROOT / 'work' / dataset / 'cache'
    os.environ.update(CUDA_VISIBLE_DEVICES='' if device == 'cpu' else device,
        CUDA_DEVICE_ORDER='PCI_BUS_ID', YOLO_CONFIG_DIR=str(cache / 'ultralytics'),
        STUDY_LABEL_CACHE_DIR=str(cache / 'labels'), DWD_LABEL_CACHE_DIR=str(cache / 'labels'),
        MPLCONFIGDIR=str(cache / 'matplotlib'), MPLBACKEND='Agg', YOLO_AUTOINSTALL='false',
        WANDB_MODE='disabled', NO_ALBUMENTATIONS_UPDATE='1', TOKENIZERS_PARALLELISM='false',
        MLFLOW_DISABLE_AGENT_HINT='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    for sub in ['ultralytics/Ultralytics', 'labels', 'matplotlib']:
        (cache / sub).mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(ROOT / f'src/datasets/{dataset}'), str(ROOT / 'vendor')]
    if dataset == 'voc':
        sys.meta_path.insert(0, VOCHistoricalTrainer())
    import torch
    import ultralytics
    from ultralytics.utils import SETTINGS, torch_utils
    assert Path(ultralytics.__file__).resolve() == (ROOT / 'vendor/ultralytics/__init__.py').resolve()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch_utils.get_flops = lambda *args, **kwargs: 0.
    for key in ['wandb', 'mlflow', 'comet', 'clearml', 'neptune', 'hub', 'tensorboard', 'raytune']:
        if key in SETTINGS:
            SETTINGS[key] = False
    if device != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f'Expected one visible CUDA device; requested {device!r}.')
        torch.cuda.set_device(0)
    return 'cpu' if device == 'cpu' else 0
