import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def save_yaml(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def checkpoint(key):
    record = load_yaml(ROOT / 'configs/checkpoints.yaml')[key]
    path = ROOT / record['path']
    if digest(path) != record['sha256']:
        raise ValueError(f'Checkpoint hash mismatch: {path}')
    return path


def recipe(dataset, variant='requested'):
    config = load_yaml(ROOT / f'configs/recipes/{dataset}.yaml')
    config['recipe'] = variant
    config['selection'] = ('Target-B COCO AP50:95' if dataset == 'goodwill'
                           else 'Source-validation VOC2007 AP50')
    if variant == 'full_spar':
        config['recipe'] = variant
        config['method'].update(text_weight=.2, transport_weight=2., text_basis='clip')
        config['semantic_objective'] = 'Historical final-layer matched singleton Sinkhorn + native KL'
    return config
