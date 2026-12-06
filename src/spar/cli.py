import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
from .common import ROOT, checkpoint, digest, read, write, load_yaml, save_yaml, recipe
from .data import prepare, bind_training_assets


def adaptation(dataset):
    import rtdetr_adaptation as module
    return module


def validator_class(dataset, module, plan=None):
    if dataset == 'goodwill':
        import training_recipe
        training_recipe.ROOT = ROOT / 'work/goodwill'
        return training_recipe.classes(module, plan or {})[1]
    if dataset == 'dwd':
        from dwd_validator import DWDValidator
        return DWDValidator
    from voc_validator import VOCValidator
    return VOCValidator


def check(args, config):
    import torch
    module = adaptation(args.dataset)
    path = checkpoint(args.dataset)
    model = module.RTDETR(str(path)).model.float().eval()
    names = list(load_yaml(ROOT / f'configs/classes/{args.dataset}.yaml')['names'].values())
    assert module.ordered_names(model.names) == names
    head = model.model[-1]
    assert head.enc_score_head.out_features == len(names)
    assert len(head.dec_score_head) == 6 and head.num_queries == 300
    for tensor in model.state_dict().values():
        if tensor.is_floating_point():
            assert torch.isfinite(tensor).all()
    result = dict(dataset=args.dataset, checkpoint=str(path), sha256=digest(path),
        classes=names, parameters=sum(p.numel() for p in model.parameters()),
        bundled_library=True, checkpoint_loaded=True)
    if args.assets:
        result['training_asset_binding'] = bind_training_assets(args.dataset, args.recipe)
        bank, prototypes, targets = module.load_source_text()
        assert prototypes.shape[0] == len(names)
        registry = module.TextTargetRegistry(bank)
        records = read(ROOT / f'work/{args.dataset}/data/source_train_records.json')
        # Exercise real GT-to-text association, including a spread of source images.
        indices = sorted(set([0, len(records)-1] + list(range(0, len(records), max(1, len(records)//32)))))
        for index in indices:
            record = records[index]
            rows = [line.split() for line in Path(record['yolo_label']).read_text().splitlines() if line.strip()]
            import numpy as np
            labels = np.array([int(row[0]) for row in rows])
            boxes = np.array([[float(v) for v in row[1:]] for row in rows], np.float32).reshape(-1, 4)
            registry.targets_for_original_gt(record['yolo_image'], labels, boxes)
        result['source_GT_to_text_cases_checked'] = len(indices)
    write(ROOT / f'work/{args.dataset}/check.json', result)
    print(json.dumps(result, indent=2), flush=True)


def evaluation(args, config, device):
    import torch
    module = adaptation(args.dataset)
    cls = validator_class(args.dataset, module)
    model_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else checkpoint(args.dataset)
    splits = config['targets'] if args.split == 'target' else [args.split]
    base = ROOT / 'work' / args.dataset
    output = Path(args.output).expanduser().resolve() if args.output else ROOT / 'outputs/evaluation' / args.dataset
    rows = []
    for split in splits:
        source_config = base / f'data/{split}.yaml'
        if not source_config.is_file():
            raise ValueError(f'Invalid split {split!r} for {args.dataset}.')
        data_config = load_yaml(source_config)
        expected = len((base / f'data/{split}.txt').read_text().splitlines())
        folder = output / (f'fixture_{args.limit}_{split}' if args.limit else split)
        folder.mkdir(parents=True, exist_ok=True)
        if args.limit:
            selected = read(base / f'data/{split}_records.json')[:args.limit]
            assert selected
            listing = folder / 'images.txt'
            listing.write_text('\n'.join(row['yolo_image'] for row in selected)+'\n')
            data_config.update(val=str(listing), test=str(listing))
            if args.dataset in ['dwd', 'voc']:
                manifest = folder / 'records.json'
                write(manifest, selected)
                data_config[f'{args.dataset}_manifest'] = str(manifest)
            expected = len(selected)
        local_config = folder / 'data.yaml'
        save_yaml(local_config, data_config)
        model = module.RTDETR(str(model_path)).model.float().eval()
        validator = cls(args=dict(data=str(local_config), imgsz=640 if args.dataset == 'goodwill' else 1344,
            batch=args.batch or config['train_args']['batch'], device=device,
            workers=args.workers if args.workers is not None else 0 if device == 'cpu' else 2,
            save_json=True, plots=False, conf=.001, max_det=100 if args.dataset == 'goodwill' else 300,
            rect=False, half=False, channels_last=False, project=str(folder.parent), name=folder.name, exist_ok=True))
        validator(model=model)
        assert len(validator.dataloader.dataset) == expected
        if args.dataset == 'goodwill':
            result = dict(validator.voc_values, AP50_95=100*validator.last_values['AP_all'],
                AP50=100*validator.last_values['AP_50'], AP75=100*validator.last_values['AP_75'])
        else:
            result = dict(validator.last_values)
        result.update(dataset=args.dataset, split=split, images=expected, fixture=bool(args.limit),
            checkpoint=str(model_path), checkpoint_sha256=digest(model_path), precision='FP32; TF32 off')
        write(folder / 'evaluation_summary.json', result)
        rows.append(result)
        print(json.dumps({key: result[key] for key in ['dataset','split','images','fixture','VOC07_mAP50','AP50_95']}), flush=True)
        del model, validator
        gc.collect()
        if device != 'cpu':
            torch.cuda.empty_cache()
    summary = dict(dataset=args.dataset, full_benchmark=not bool(args.limit), splits=rows,
        equal_domain_mean_VOC07_mAP50=sum(row['VOC07_mAP50'] for row in rows)/len(rows),
        equal_domain_mean_COCO_AP50_95=sum(row['AP50_95'] for row in rows)/len(rows))
    write(output / ('fixture_summary.json' if args.limit else 'summary.json'), summary)


def build_trainer(args, config, device, bind_assets=True):
    module = adaptation(args.dataset)
    base = ROOT / 'work' / args.dataset
    if bind_assets:
        bind_training_assets(args.dataset, args.recipe)
    stage1 = checkpoint(config['stage1'])
    selection = base / ('data/selection_B.yaml' if args.dataset == 'goodwill' else 'data/source_val.yaml')
    module.STAGE1 = module.STAGE1_SNAPSHOT = stage1
    module.FOUNDATION = checkpoint('foundation')
    module.DATA = selection
    module.TRAIN_LIST = base / 'data/source_train.txt'
    output = Path(args.output).expanduser().resolve() if args.output else ROOT / 'outputs/training' / args.dataset / args.recipe
    options = dict(config['train_args'], model=str(stage1), data=str(selection),
        project=str(output.parent), name=output.name, device=device, exist_ok=False)
    for key in ['batch','workers','epochs']:
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    if args.dataset in ['goodwill','dwd']:
        import training_recipe
        training_recipe.ROOT = base
        training_recipe.PHYSICAL_GPU = args.device
        all_splits = read(ROOT / 'data/splits.json')[args.dataset]
        plan = dict(stage1=str(stage1), variants={args.recipe: {'method':config['method']}},
            workers=options['workers'], splits={split:str(base/f'data/{split}.txt') for split in all_splits},
            target_domains=config['targets'], method_version='historical matched RT-DETR implementation',
            geometry='short800/max1333, right/bottom stride32 padding' if args.dataset=='dwd' else '640x640 stretch')
        write(base / 'experiment_plan.json', plan)
        trainer_class, _ = training_recipe.classes(module, plan)
        trainer = trainer_class(args.recipe, options['seed'], options['batch'], overrides=options)
    else:
        module.HERE = output.parent
        trainer = module.SemanticRTDETRTrainer(overrides=options, method=module.Method(**config['method']))
    return trainer


def train(args, config, device):
    module = adaptation(args.dataset)
    trainer = build_trainer(args, config, device)
    trainer.train()
    best = Path(trainer.best)
    if not best.is_file():
        raise FileNotFoundError('Training did not produce a selected best checkpoint.')
    destination = best.with_name('best_recovered.pt')
    module.export_recovered_checkpoint(best, checkpoint('foundation'), config['alpha'], destination,
                                       bn_transport='wasserstein')
    write(best.parent.parent / 'completed.json', dict(raw=str(best), recovered=str(destination),
        recipe=config, selected_by=config['selection'], checkpoint_sha256=digest(destination)))
    print(f'Recovered checkpoint: {destination}', flush=True)


def recover(args, config):
    if not args.checkpoint:
        raise ValueError('Recover requires --checkpoint pointing to a raw Stage-2 checkpoint.')
    import torch
    module = adaptation(args.dataset)
    source = Path(args.checkpoint).expanduser().resolve()
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state.get('inference_only'):
        raise ValueError('Input is an inference-only deployment checkpoint. Supply a raw Stage-2 checkpoint for recovery.')
    if state.get('visual_prior_recovery', {}).get('coefficient', 0) > 0:
        raise ValueError('Input already has visual-prior recovery. Supply a raw Stage-2 checkpoint.')
    del state
    destination = Path(args.output).expanduser().resolve() if args.output else source.with_name(source.stem + '_recovered.pt')
    if destination.exists():
        raise FileExistsError(f'Choose a new output path: {destination}')
    fraction = config['alpha'] if args.alpha is None else args.alpha
    print(module.export_recovered_checkpoint(source, checkpoint('foundation'), fraction, destination,
                                            bn_transport='wasserstein'), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Portable historical RT-DETR-L recipes and evaluation.')
    parser.add_argument('action', choices=['prepare','check','train','evaluate','recover'])
    parser.add_argument('--dataset', choices=['goodwill','dwd','voc','all'], required=True)
    parser.add_argument('--device', default='cpu', help='cpu, a CUDA index such as 2, or a GPU UUID')
    parser.add_argument('--paths', help='Dataset-root YAML; defaults to paths.local.yaml or paths.yaml')
    parser.add_argument('--recipe', choices=['requested','full_spar'], default='full_spar')
    parser.add_argument('--checkpoint')
    parser.add_argument('--split', default='target', help='target = all target domains; or source_val / a domain name')
    parser.add_argument('--batch', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--output')
    parser.add_argument('--limit', type=int, help='Smoke fixture: evaluate only the first N images; not a benchmark score')
    parser.add_argument('--assets', action='store_true', help='Also verify source-only teacher and GT/text binding')
    parser.add_argument('--verify-images', action='store_true', help='Hash every image during preparation')
    parser.add_argument('--dry-run', action='store_true', help='Print the selected recipe without importing Torch or training')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.limit is not None and args.action != 'evaluate':
        parser.error('--limit is only supported for evaluation fixtures; use --dry-run to inspect training.')
    if args.dataset == 'all':
        if args.action in ['train','recover'] or args.checkpoint or args.output:
            parser.error('Choose one dataset for train/recover or custom checkpoint/output paths.')
        position = sys.argv.index('--dataset') + 1
        for dataset in ['goodwill','dwd','voc']:
            command = [sys.executable, str(ROOT/'run.py'), *sys.argv[1:]]
            command[position+1] = dataset
            subprocess.run(command, check=True)
        return
    config = recipe(args.dataset, args.recipe)
    if args.alpha is not None:
        if not 0 <= args.alpha <= 1:
            parser.error('--alpha must be between 0 and 1')
        config['alpha'] = args.alpha
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    if args.action in ['prepare','train','evaluate'] or (args.action == 'check' and args.assets):
        prepare(args.dataset, args.paths, args.verify_images)
    if args.action == 'prepare':
        print(f'Prepared {args.dataset}; original images and annotations unchanged.')
        return
    from .runtime import configure
    device = configure(args.dataset, args.device)
    if args.action == 'check':
        check(args, config)
    elif args.action == 'evaluate':
        evaluation(args, config, device)
    elif args.action == 'train':
        train(args, config, device)
    else:
        recover(args, config)
