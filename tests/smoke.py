"""CPU checks of native semantic gradients, cache portability and recovery math."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spar.common import ROOT, checkpoint, write, read
from spar.runtime import configure


def equal(a, b):
    import torch
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def main(dataset):
    configure(dataset, 'cpu')
    import torch
    import rtdetr_adaptation as a
    from text_data import recover_visual_backbone
    bank, prototypes, targets = a.load_source_text()
    original = torch.load(ROOT / f'assets/{dataset}/bank.pt', map_location='cpu', weights_only=True)
    for key in original:
        if key != 'annotation_index':
            assert equal(original[key], bank[key]), key
    binding = read(ROOT / f'work/{dataset}/assets/path_binding.json')
    teacher_file = 'teacher_clean.pt' if dataset == 'goodwill' and binding['recipe'] == 'full_spar' else 'teacher.pt'
    original_targets = torch.load(ROOT / f'assets/{dataset}/{teacher_file}', map_location='cpu', weights_only=True)
    for key in original_targets:
        if key != 'manifest_hash':
            assert equal(original_targets[key], targets[key]), key
    c = len(prototypes)
    probability = targets['probabilities_by_structure']
    candidates = torch.nonzero((targets['reliability'] > 0) & (probability.sum(1) > .99)).flatten()
    selected = candidates[:2]
    assert len(selected) == 2
    labels = probability[selected].argmax(1)
    torch.manual_seed(1024)
    # Analytic loss inputs exercise the implementation; these are not detector predictions or benchmark scores.
    z = torch.randn(2, 1, 8, c, requires_grad=True)
    boxes = torch.rand(2, 1, 8, 4, requires_grad=True)
    batch = dict(cls=labels, bboxes=torch.tensor([[.3,.3,.2,.2],[.7,.7,.2,.2]]),
        batch_idx=torch.tensor([0,0]), gt_groups=[2])
    method = a.Method(text_weight=.2, transport_weight=2., text_basis='clip')
    criterion = a.SemanticCriterion(prototypes, targets, method).train()
    criterion.context = dict(text_idx=selected[:,None].repeat(1,3), epoch=1)
    terms = criterion((boxes, z), batch)
    kd_gradient = torch.autograd.grad(terms['loss_text_kd'], z, retain_graph=True)[0]
    ot_gradient = torch.autograd.grad(terms['loss_semantic_transport'], z, retain_graph=True)[0]
    assert torch.isfinite(kd_gradient).all() and kd_gradient.abs().sum() > 0
    assert torch.isfinite(ot_gradient).all() and ot_gradient.abs().sum() > 0
    total = sum(terms.values())
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(z.grad).all()
    assert criterion.last['transport_residual'] <= .02
    def model(path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        return (state.get('ema') or state['model']).float()
    detector, prior = model(checkpoint(dataset)), model(checkpoint('foundation'))
    before = {key: value.clone() for key,value in detector.state_dict().items()}
    prefix = f'model.{len(detector.model)-1}.'
    coefficient = .37
    changed = recover_visual_backbone(detector, prior, coefficient, bn_transport='wasserstein')
    head, integer = 0, 0
    for key,value in detector.state_dict().items():
        initial = before[key]
        if key.startswith(prefix) or not initial.is_floating_point():
            assert torch.equal(value, initial), key
            head += int(key.startswith(prefix))
            integer += int(not initial.is_floating_point())
        else:
            reference = prior.state_dict()[key]
            expected = (((1-coefficient)*initial.clamp_min(0).sqrt()+coefficient*reference.clamp_min(0).sqrt()).square()
                        if key.endswith('running_var') else (1-coefficient)*initial+coefficient*reference)
            assert torch.equal(value, expected), key
    assert changed > 0 and head > 0 and integer > 0
    import ultralytics.engine.trainer as native_trainer
    actual_trainer = Path(native_trainer.__file__).resolve()
    expected_trainer = ROOT / ('vendor/overlays/voc_engine_trainer.py' if dataset == 'voc' else 'vendor/ultralytics/engine/trainer.py')
    assert actual_trainer == expected_trainer
    result = dict(dataset=dataset, state='passed', cpu_only=True,
        cached_embedding_and_posterior_tensors_unchanged=True,
        native_KL_gradient_L1=float(kd_gradient.abs().sum()),
        conditional_Sinkhorn_gradient_L1=float(ot_gradient.abs().sum()),
        sinkhorn_marginal_residual=criterion.last['transport_residual'],
        recovery_visual_tensors=changed, unchanged_decoder_tensors=head,
        unchanged_integer_buffers=integer, trainer=str(actual_trainer),
        model_files_modified=False, analytic_loss_inputs=True, benchmark_scores_produced=False)
    write(ROOT / f'reports/verification/{dataset}_components.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['goodwill','dwd','voc'], required=True)
    main(parser.parse_args().dataset)
