"""Behaviour cloning with the original data order and validation selection rule."""
import argparse
import csv
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import ROOT, VARIANTS, config, configure, run_path, sha256, validate_run, write_json
from .data import load, transition_indices
from .models import build_model


@torch.inference_mode()
def action_metrics(model, loader):
    model.eval()
    loss_sum = correct = total = 0
    for image, mission, direction, action in loader:
        logits = model(image, mission, direction)
        loss_sum += nn.functional.cross_entropy(logits, action, reduction='sum').item()
        correct += (logits.argmax(1) == action).sum().item()
        total += len(action)
    return {'loss': loss_sum / total, 'accuracy': correct / total, 'transitions': total}


def run(variant, seed, fraction, output_root, data_dir=None):
    validate_run(variant, seed, fraction)
    cfg = config(); configure(seed, cfg['torch_threads'])
    manifest, episodes, tensors = load(data_dir)
    ids = transition_indices(episodes, manifest['nested_training_subsets'][str(fraction)])
    val_ids = transition_indices(episodes, manifest['splits']['validation'])
    heldout_ids = transition_indices(episodes, manifest['splits']['heldout'])
    generator = torch.Generator().manual_seed(cfg['shuffle_seed'])

    def loader(indices, shuffle=False):
        return DataLoader(TensorDataset(*(x[indices] for x in tensors)), batch_size=cfg['batch_size'],
                          shuffle=shuffle, generator=generator if shuffle else None, num_workers=0)

    train_loader = loader(ids, True)
    val_loader = loader(val_ids)
    model = build_model(variant)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    output = run_path(output_root, variant, fraction, seed).resolve()
    if output.is_relative_to((ROOT / 'results').resolve()):
        raise ValueError('Published results are read-only; use runs/ or another new output root')
    output.mkdir(parents=True, exist_ok=False)
    run_meta = {'variant': variant, 'initialization_seed': seed, 'fraction': fraction,
                'config': cfg, 'train_episodes': len(manifest['nested_training_subsets'][str(fraction)]),
                'train_transitions': len(ids), 'validation_transitions': len(val_ids),
                'dataset_sha256': manifest['dataset_sha256'],
                'parameter_count': sum(x.numel() for x in model.parameters())}
    write_json(output / 'run_config.json', run_meta)
    best_acc, best_epoch, stale = -1., 0, 0
    start = time.perf_counter()
    with (output / 'history.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['epoch', 'train_loss', 'train_accuracy', 'validation_loss',
                                                   'validation_accuracy', 'elapsed_seconds', 'selected'])
        writer.writeheader()
        for epoch in range(1, cfg['epochs'] + 1):
            model.train()
            train_loss = train_correct = count = 0
            for image, mission, direction, action in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(image, mission, direction)
                loss = nn.functional.cross_entropy(logits, action)
                loss.backward(); optimizer.step()
                train_loss += loss.item() * len(action)
                train_correct += (logits.argmax(1) == action).sum().item()
                count += len(action)
            val = action_metrics(model, val_loader)
            selected = val['accuracy'] > best_acc
            if selected:
                best_acc, best_epoch, stale = val['accuracy'], epoch, 0
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch,
                            'validation_accuracy': best_acc, 'run_config': run_meta}, output / 'checkpoint.pt')
            else:
                stale += 1
            row = {'epoch': epoch, 'train_loss': train_loss / count, 'train_accuracy': train_correct / count,
                   'validation_loss': val['loss'], 'validation_accuracy': val['accuracy'],
                   'elapsed_seconds': time.perf_counter() - start, 'selected': selected}
            writer.writerow(row); stream.flush()
            print(f'{variant} seed={seed} fraction={fraction} epoch={epoch}: {row}', flush=True)
            if stale >= cfg['early_stopping_patience']: break
    training_seconds = time.perf_counter() - start
    checkpoint = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    write_json(output / 'training_summary.json', {
        'best_epoch': best_epoch, 'epochs_completed': epoch, 'best_validation_accuracy': best_acc,
        'heldout_action_metrics': action_metrics(model, loader(heldout_ids)),
        'training_seconds': training_seconds, 'checkpoint_sha256': sha256(output / 'checkpoint.pt')})
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--fraction', type=float, choices=(.2, .5, 1.), default=1.)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'runs/reproduction')
    parser.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    print(run(args.variant, args.seed, args.fraction, args.output_root, args.data_dir))
