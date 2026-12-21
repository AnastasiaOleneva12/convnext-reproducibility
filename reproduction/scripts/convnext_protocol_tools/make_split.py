#!/usr/bin/env python3
"""Create one reproducible stratified 45k/5k CIFAR-100 split, shared by all seeds."""
import argparse
from pathlib import Path
import hashlib
import numpy as np
from torchvision.datasets import CIFAR100


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-path', default='/content/cifar_data')
    p.add_argument('--out', required=True)
    p.add_argument('--split-seed', type=int, default=2026)
    args = p.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with np.load(out) as f:
            tr = f['train_idx']; va = f['val_idx']
        print('Existing split reused:', out)
    else:
        data = CIFAR100(args.data_path, train=True, download=True)
        y = np.asarray(data.targets)
        assert len(y) == 50000 and np.unique(y).size == 100
        rng = np.random.default_rng(args.split_seed)
        tr, va = [], []
        for c in range(100):
            indices = np.flatnonzero(y == c)
            assert len(indices) == 500
            rng.shuffle(indices)
            va.extend(indices[:50]); tr.extend(indices[50:])
        tr = np.asarray(tr, dtype=np.int32)
        va = np.asarray(va, dtype=np.int32)
        rng.shuffle(tr); rng.shuffle(va)
        np.savez_compressed(out, train_idx=tr, val_idx=va)
        print('Split created:', out)
    assert len(tr) == 45000 and len(va) == 5000
    assert len(set(tr) & set(va)) == 0
    assert len(set(tr) | set(va)) == 50000
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print('Train:',len(tr),'Val:',len(va),'SHA256:',digest)

if __name__ == '__main__':
    main()
