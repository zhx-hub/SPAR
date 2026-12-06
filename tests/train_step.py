"""Exercise one real training update, checkpoint save, and checkpoint reload."""
import argparse
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spar.common import ROOT, recipe, write
from spar.runtime import configure
from spar.cli import build_trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['goodwill','dwd','voc'], required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    device = configure(args.dataset, args.device)
    import torch
    import rtdetr_adaptation as a
    with tempfile.TemporaryDirectory(prefix=f'rtdetr_{args.dataset}_train_', dir='/tmp') as temp:
        options = Namespace(dataset=args.dataset, recipe='full_spar', device=args.device,
            batch=1, workers=0, epochs=1, output=str(Path(temp)/'run'))
        trainer = build_trainer(options, recipe(args.dataset,'full_spar'), device)
        trainer._setup_train()
        trainer.epoch = 0
        trainer._model_train()
        trainer.optimizer.zero_grad(set_to_none=True)
        raw = next(iter(trainer.train_loader))
        batch = trainer.preprocess_batch(raw)
        parameter = next(p for p in trainer.model.parameters() if p.requires_grad)
        before = parameter.detach().clone()
        losses, items = trainer.model(batch)
        loss = losses.sum()
        assert torch.isfinite(loss)
        trainer.scaler.scale(loss).backward()
        gradients = [p.grad for p in trainer.model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        trainer.optimizer_step()
        assert not torch.equal(parameter.detach(), before)
        assert trainer.ema.updates == 1
        trainer.fitness = trainer.best_fitness = 0.
        trainer.metrics = {}
        trainer.save_model()
        assert trainer.best.is_file()
        loaded = a.RTDETR(str(trainer.best)).model.float().eval()
        assert a.ordered_names(loaded.names) == a.ordered_names(trainer.model.names)
        assert all(torch.isfinite(p).all() for p in loaded.parameters())
        result = dict(state='passed', dataset=args.dataset, optimizer_updates=1,
            loss=float(loss.detach()), image_shape=list(batch['img'].shape),
            backward=True, parameters_updated=True, checkpoint_saved=True, checkpoint_reloaded=True,
            device=str(device), temporary_training_files_removed=True)
        write(ROOT/f'reports/training_checks/{args.dataset}.json', result)
        print(result, flush=True)


if __name__ == '__main__':
    main()
