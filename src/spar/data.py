"""Materialize label views and path bindings; never rewrite original datasets."""
import gzip
import hashlib
import json
from pathlib import Path
from .common import ROOT, digest, read, write, load_yaml, save_yaml, recipe


def paths_file(path=None):
    if path:
        return Path(path).expanduser().resolve()
    return ROOT / 'configs/paths.yaml'


def read_snapshot(dataset, split):
    entry = read(ROOT / 'data/splits.json')[dataset][split]
    path = ROOT / entry['manifest']
    if digest(path) != entry['manifest_sha256']:
        raise ValueError(f'Annotation snapshot changed: {path}')
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def prepare(dataset, paths=None, verify_images=False):
    path_config = paths_file(paths)
    if not path_config.is_file():
        raise FileNotFoundError('Copy configs/paths.example.yaml to configs/paths.yaml and set dataset roots.')
    roots = {}
    for key, value in load_yaml(path_config).items():
        path = Path(value).expanduser()
        roots[key] = (path if path.is_absolute() else path_config.parent / path).resolve()
    if 'voc' in roots:
        roots['voc_source'] = roots['voc'] / 'source'
        roots['voc_artistic'] = roots['voc'] / 'artistic'
    splits = read(ROOT / 'data/splits.json')[dataset]
    base = ROOT / 'work' / dataset
    signature = dict(paths_sha256=digest(path_config),
        manifests={name: value['manifest_sha256'] for name, value in splits.items()})
    ready = base / 'prepared.json'
    if ready.exists() and read(ready).get('signature') == signature and not verify_images:
        return base
    names = load_yaml(ROOT / f'configs/classes/{dataset}.yaml')['names']
    for split in splits:
        records = read_snapshot(dataset, split)
        result, images = [], []
        for record in records:
            location = record['image_location']
            image = roots[location['root']] / location['path']
            if not image.is_file():
                raise FileNotFoundError(f'Missing dataset image: {image}; edit {path_config}')
            if verify_images and record.get('image_sha256') and digest(image) != record['image_sha256']:
                raise ValueError(f'Dataset image content changed: {image}')
            view = base / 'images' / split / record['view_name']
            label = base / 'labels' / split / (Path(record['view_name']).stem + '.txt')
            view.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            if view.is_symlink():
                if view.resolve() != image.resolve():
                    view.unlink()
            elif view.exists():
                raise FileExistsError(f'Refusing to replace a regular image file: {view}')
            if not view.exists():
                view.symlink_to(image)
            annotation_bytes = record['label_text'].encode()
            if hashlib.sha256(annotation_bytes).hexdigest() != record['label_sha256']:
                # The historical Goodwill labels use Windows CRLF line endings.
                annotation_bytes = record['label_text'].replace('\n', '\r\n').encode()
            if hashlib.sha256(annotation_bytes).hexdigest() != record['label_sha256']:
                raise ValueError('Annotation text hash mismatch')
            label.write_bytes(annotation_bytes)
            output = {k: v for k, v in record.items() if k not in ['label_text', 'bank_aliases']}
            output.update(image=str(image), yolo_image=str(view), yolo_label=str(label))
            result.append(output)
            images.append(str(view))
        assert len(images) == len(set(images)) == splits[split]['images']
        listing = base / f'data/{split}.txt'
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text('\n'.join(images) + '\n')
        manifest = base / f'data/{split}_records.json'
        write(manifest, result)
        config = dict(path=str(base), train=str(base / 'data/source_train.txt'), val=str(listing),
            test=str(listing), names=names, nc=len(names))
        if dataset in ['dwd', 'voc']:
            config[f'{dataset}_manifest'] = str(manifest)
        if dataset == 'voc':
            config['eval_class_ids'] = [1, 2, 6, 7, 11, 14] if split in ['comic', 'watercolor'] else list(range(20))
        save_yaml(base / f'data/{split}.yaml', config)
    if dataset == 'goodwill':
        save_yaml(base / 'data/selection_B.yaml', load_yaml(base / 'data/target_B.yaml'))
    # Verify source and validation memberships after resolving the generated view links.
    memberships = {s: {str(Path(p).resolve()) for p in (base / f'data/{s}.txt').read_text().splitlines()} for s in splits}
    assert not memberships['source_train'] & memberships['source_val']
    for split in recipe(dataset)['targets']:
        assert not memberships['source_train'] & memberships[split]
    write(ready, dict(state='prepared', signature=signature,
        counts={s: len(v) for s, v in memberships.items()}, originals_modified=False))
    return base


def bind_training_assets(dataset, variant='requested'):
    """Rebind path-only cache fields; retain every embedding, posterior and text ID."""
    import torch
    base = ROOT / 'work' / dataset
    source = ROOT / 'assets' / dataset
    records = read_snapshot(dataset, 'source_train')
    prepared = read(base / 'data/source_train_records.json')
    aliases = {}
    for original, current in zip(records, prepared):
        if not original.get('image_sha256') or digest(current['image']) != original['image_sha256']:
            raise ValueError(f'Source image differs from the teacher snapshot: {current["image"]}')
        for alias in original['bank_aliases']:
            aliases[alias] = str(Path(current['image']).resolve())
    bank_path = source / 'bank.pt'
    teacher_path = source / ('teacher_clean.pt' if dataset == 'goodwill' and variant == 'full_spar' else 'teacher.pt')
    assert bank_path.is_file() and teacher_path.is_file()
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    targets = torch.load(teacher_path, map_location='cpu', weights_only=True)
    old_index = bank['annotation_index']
    unknown = set(old_index) - aliases.keys()
    if unknown:
        raise ValueError(f'Text bank contains an unbound source image: {next(iter(unknown))}')
    bank['annotation_index'] = {aliases[key]: value for key, value in old_index.items()}
    image_paths = sorted({str(Path(p).resolve()) for p in (base / 'data/source_train.txt').read_text().splitlines()})
    assert set(bank['annotation_index']) == set(image_paths)
    current_hash = hashlib.sha256(('\n'.join(image_paths) + '\n').encode()).hexdigest()
    original_hash = targets['manifest_hash']
    targets['manifest_hash'] = current_hash
    assert hashlib.sha256(json.dumps(sorted(bank['embeddings'])).encode()).hexdigest() == targets['vocab_sha256']
    (base / 'assets').mkdir(parents=True, exist_ok=True)
    torch.save(bank, base / 'assets/bank.pt')
    torch.save(targets, base / 'assets/teacher.pt')
    binding = dict(dataset=dataset, recipe=variant, images=len(image_paths),
        original_bank_sha256=digest(bank_path), original_teacher_sha256=digest(teacher_path),
        old_path_manifest_hash=original_hash, new_path_manifest_hash=current_hash,
        source_image_content_hashes_verified=True,
        annotation_snapshot_sha256=read(ROOT / 'data/splits.json')[dataset]['source_train']['manifest_sha256'],
        paths_only_changed=True, vocabulary_sha256=targets['vocab_sha256'])
    write(base / 'assets/path_binding.json', binding)
    return binding
