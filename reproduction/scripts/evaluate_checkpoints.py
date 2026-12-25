#!/usr/bin/env python3
"""Re-evaluate 9 validation-selected checkpoints without retraining.

Run on trusted checkpoints only. Evaluates the LIVE model ('model'), not EMA.

Example:
python convnext_evaluate_checkpoints.py \
  --root /content/drive/MyDrive/convnext_repro \
  --repo /content/drive/MyDrive/convnext_repro/github_export/code \
  --data-path /content/cifar_data
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='Training-artifact root on Drive')
    p.add_argument('--repo', type=Path, required=True, help='Exported model code directory')
    p.add_argument('--data-path', type=Path, required=True, help='Local CIFAR-100 cache')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--output', type=Path, default=None)
    return p.parse_args()


def load_reference(path):
    with path.open(newline='', encoding='utf-8') as f:
        return {(r['model'], int(r['seed'])): r for r in csv.DictReader(f)}


def main():
    args = parse_args()
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR100
    from torchvision import transforms
    import timm

    root = args.root.resolve()
    code = args.repo.resolve()
    assert (code / 'models/Proposed.py').is_file(), code
    assert (code / 'models/matched_resnet.py').is_file(), code
    assert (code / 'models/ProposedAblations.py').is_file(), code

    split_path = root / 'splits/cifar100_45k_5k_seed2026.npz'
    assert split_path.exists(), split_path
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    expected_split_hash = '6035bf41a6a59421c15ea2ce7586b5d469c8387ffde54e4fddd79c686260f467'
    assert split_hash == expected_split_hash, ('Wrong CIFAR-100 split:', split_hash)
    with np.load(split_path) as split:
        train_idx = split['train_idx']
        val_idx = split['val_idx']
    assert len(train_idx) == 45000 and len(val_idx) == 5000
    assert len(np.unique(train_idx)) == 45000 and len(np.unique(val_idx)) == 5000
    assert len(np.intersect1d(train_idx, val_idx)) == 0

    # IMPORTANT: Import the models only from the exported repository code.
    sys.path.insert(0, str(code))
    import models.Proposed  # noqa: F401
    import models.ProposedAblations  # noqa: F401
    import models.matched_resnet  # noqa: F401

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}; torch={torch.__version__}; timm={timm.__version__}', flush=True)
    if device.type != 'cuda':
        print('NOTE: CPU inference is supported but slower.', flush=True)
    torch.backends.cudnn.benchmark = True  # same evaluation regime as main.py

    # This is the exact unaugmented CIFAR-100 validation/test transform in datasets.py.
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])
    args.data_path.mkdir(parents=True, exist_ok=True)
    train_all = CIFAR100(root=str(args.data_path), train=True, download=True, transform=tfm)
    val_data = Subset(train_all, val_idx.tolist())
    test_data = CIFAR100(root=str(args.data_path), train=False, download=True, transform=tfm)

    def loader(dataset):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, drop_last=False,
                          pin_memory=(device.type == 'cuda'))

    val_loader = loader(val_data)
    test_loader = loader(test_data)
    reference = load_reference(root / 'final_test_results.csv')

    @torch.inference_mode()
    def evaluate(model, dl):
        model.eval()
        c1 = c5 = n = 0
        for images, labels in dl:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast('cuda', enabled=(device.type == 'cuda')):
                pred = model(images)
            assert pred.shape[1] == 100
            top = pred.topk(5, dim=1).indices
            c1 += int((top[:, 0] == labels).sum().item())
            c5 += int((top == labels[:, None]).any(dim=1).sum().item())
            n += len(labels)
        return round(100 * c1 / n, 6), round(100 * c5 / n, 6), n

    configurations = [
        ('Proposed Tiny 1x1', 'proposed_tiny', 1, 'proposed_tiny_stem1'),
        ('Proposed Tiny 2x2', 'proposed_tiny', 2, 'proposed_tiny_stem2'),
        ('ResNet matched', 'resnet18_matched', 1, 'resnet18_matched'),
    ]
    # Verify existence of all expected checkpoints BEFORE evaluating any test image.
    items = []
    for display_name, model_name, stem, prefix in configurations:
        for seed in args.seeds:
            name = f'{prefix}_seed{seed}_75ep'
            run = root / 'outputs' / name
            checkpoint = run / 'checkpoint-best.pth'
            log_path = run / 'log.txt'
            assert checkpoint.is_file(), checkpoint
            assert log_path.is_file(), log_path
            assert (display_name, seed) in reference, (display_name, seed)
            items.append((display_name, model_name, stem, seed, name, checkpoint, log_path))
    print(f'Preflight OK: {len(items)} best checkpoints, verified split, reference CSV.', flush=True)

    rows = []
    for index, (display_name, model_name, stem, seed, name, checkpoint, log_path) in enumerate(items, start=1):
        print(f'[{index}/{len(items)}] {name}', flush=True)
        kwargs = dict(pretrained=False, num_classes=100, input_size=32,
                      stem_patch_size=stem, drop_path_rate=0.1)
        model = timm.create_model(model_name, **kwargs)
        # Only use checkpoint files produced by the user's own trusted training runs.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert 'model' in saved, ('No live model state in', checkpoint)
        model.load_state_dict(saved['model'], strict=True)
        checkpoint_epoch = saved.get('epoch', 'unknown')
        del saved
        model.to(device).eval()
        val1, val5, nv = evaluate(model, val_loader)
        test1, test5, nt = evaluate(model, test_loader)
        assert nv == 5000 and nt == 10000
        with log_path.open(encoding='utf-8') as f:
            log_records = [json.loads(line) for line in f if line.strip()]
        logged_best_val = max(float(r['val_acc1']) for r in log_records)
        ref = reference[(display_name, seed)]
        previous1, previous5 = float(ref['test_top1']), float(ref['test_top5'])
        delta1, delta5 = round(test1 - previous1, 6), round(test5 - previous5, 6)
        # Reference CSV was rounded to two decimals. Allow small numerical differences
        # due to hardware or precision; differences >0.05 pp should be investigated.
        status = 'OK' if max(abs(delta1), abs(delta5)) <= 0.05 else 'MISMATCH'
        val_status = 'OK' if abs(val1 - logged_best_val) <= 0.05 else 'RECHECK'
        row = dict(model=display_name, seed=seed, run_id=name,
                   checkpoint_epoch=checkpoint_epoch,
                   val_top1=val1, logged_best_val_top1=round(logged_best_val, 6),
                   val_status=val_status, test_top1=test1, test_top5=test5,
                   original_top1=previous1, original_top5=previous5,
                   delta_top1_pp=delta1, delta_top5_pp=delta5, status=status)
        rows.append(row)
        print(f'  VAL {val1:.2f}% (logged best {logged_best_val:.2f}%)'
              f' | TEST Top-1 {test1:.2f}%, Top-5 {test5:.2f}%'
              f' | Δ {delta1:+.2f}/{delta5:+.2f} pp | {status}', flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    out = args.output or root / 'checkpoint_test_recheck.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', out, flush=True)
    failed = [r for r in rows if r['status'] != 'OK' or r['val_status'] != 'OK']
    print(f'RECHECK RESULT: {len(rows)-len(failed)}/{len(rows)} checks match', flush=True)
    if failed:
        print('Investigate: ', [r['run_id'] for r in failed], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
