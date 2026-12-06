"""Export one standard RT-DETR model, without optimizer/EMA/resume state."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spar.common import ROOT, digest, write, load_yaml, save_yaml
from spar.runtime import configure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['goodwill','dwd','voc'], required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--precision', choices=['fp16','fp32'], default='fp16')
    parser.add_argument('--update-manifest', action='store_true')
    args = parser.parse_args()
    source, destination = args.input.expanduser().resolve(), args.output.expanduser().resolve()
    if source == destination:
        parser.error('Use a separate output path; the original checkpoint is preserved.')
    configure(args.dataset, 'cpu')
    import torch
    state = torch.load(source, map_location='cpu', weights_only=False)
    model = state.get('ema') or state.get('model')
    if model is None:
        raise ValueError('Expected an Ultralytics checkpoint containing a native model or EMA model.')
    original = {key: tensor.detach().clone() for key,tensor in model.state_dict().items()}
    names = dict(model.names)
    if hasattr(model, 'criterion'):
        model.criterion = None
    model.eval().requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = None
    model.args = {'task':'detect', 'imgsz':640 if args.dataset == 'goodwill' else 1344}
    model = model.half() if args.precision == 'fp16' else model.float()
    dtype = torch.float16 if args.precision == 'fp16' else torch.float32
    for key,tensor in model.state_dict().items():
        expected = original[key].to(dtype) if original[key].is_floating_point() else original[key]
        assert torch.equal(tensor, expected), key
        if tensor.is_floating_point():
            assert torch.isfinite(tensor).all(), key
    assert model.names == names
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.pt.exporting')
    torch.save({'model':model, 'inference_only':True,
                'storage_dtype':'float16' if args.precision == 'fp16' else 'float32'}, temporary)
    temporary.replace(destination)
    reloaded = torch.load(destination, map_location='cpu', weights_only=False)
    assert set(reloaded) == {'model','inference_only','storage_dtype'}
    assert not reloaded['model'].training
    assert all(not p.requires_grad for p in reloaded['model'].parameters())
    actual = reloaded['model'].state_dict()
    assert actual.keys() == original.keys()
    for key,tensor in actual.items():
        expected = original[key].to(dtype) if original[key].is_floating_point() else original[key]
        assert torch.equal(tensor, expected), key
    changed = sum(not torch.equal(original[key].float(), tensor.float())
                  for key,tensor in actual.items() if tensor.is_floating_point())
    report = dict(dataset=args.dataset, source=str(source), source_sha256=digest(source),
        output=str(destination), output_sha256=digest(destination), storage_dtype=reloaded['storage_dtype'],
        source_bytes=source.stat().st_size, output_bytes=destination.stat().st_size,
        output_MiB=destination.stat().st_size/1024**2,
        model_tensors=len(actual), floating_tensors_rounded=changed,
        checkpoint_keys=list(reloaded), optimizer=False, separate_EMA=False,
        source_teacher=False, resume_state=False, original_source_modified=False,
        numerical_note='FP16 storage rounds original FP32 weights. Historical full-dataset scores refer to the source checkpoint; no bit-exact FP32 equivalence is claimed.'
        if changed else 'Stored floating-point values are unchanged.')
    if args.update_manifest:
        manifest = ROOT / 'configs/checkpoints.yaml'
        mapping = load_yaml(manifest)
        if destination != (ROOT / mapping[args.dataset]['path']).resolve():
            raise ValueError('Manifest update requires the configured deployment output path.')
        mapping[args.dataset]['sha256'] = report['output_sha256']
        mapping[args.dataset]['storage_dtype'] = report['storage_dtype']
        mapping[args.dataset]['inference_only'] = True
        save_yaml(manifest, mapping)
    write(ROOT / f'reports/inference_exports/{args.dataset}.json', report)
    print(report)


if __name__ == '__main__':
    main()
