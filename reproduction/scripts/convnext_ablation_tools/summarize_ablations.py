#!/usr/bin/env python3
"""Summarize best validation Top-1; never reads CIFAR-100 test set."""
import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/content/drive/MyDrive/convnext_repro')
    p.add_argument('--epochs', type=int, default=75)
    args = p.parse_args()
    root = Path(args.root)
    variants = [
        ('full', 'proposed_tiny'),
        ('no_saca_no_grn', 'proposed_tiny_no_saca_no_grn'),
        ('no_saca', 'proposed_tiny_no_saca'),
        ('no_grn', 'proposed_tiny_no_grn'),
    ]
    rows = []
    for name, model in variants:
        for stem in [1, 2]:
            for seed in [42, 43, 44]:
                run_id = f'{model}_stem{stem}_seed{seed}_{args.epochs}ep'
                path = root / 'outputs' / run_id / 'log.txt'
                if not path.is_file():
                    continue
                records = {}
                for line in path.read_text().splitlines():
                    if line.strip():
                        record = json.loads(line)
                        if 'epoch' in record:
                            records[int(record['epoch'])] = record
                if len(records) != args.epochs or set(records) != set(range(args.epochs)):
                    print('INCOMPLETE:', run_id, len(records), '/', args.epochs)
                    continue
                vals = [(e, r.get('val_acc1', r.get('test_acc1'))) for e, r in records.items()]
                assert all(v is not None for _, v in vals), f'Missing val_acc1: {run_id}'
                epoch, best = max(vals, key=lambda ev: float(ev[1]))
                rows.append({'variant': name, 'model': model, 'stem': stem, 'seed': seed,
                             'best_val_top1': float(best), 'best_epoch': epoch+1})
    if not rows:
        print('No complete runs found.')
        return
    df = pd.DataFrame(rows).sort_values(['variant', 'stem', 'seed'])
    out = root / 'ablation_validation_results.csv'
    df.to_csv(out, index=False)
    print('PER SEED:')
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    grouped = df.groupby(['variant','stem']).agg(
        count=('seed', 'count'),
        mean_top1=('best_val_top1','mean'),
        std_top1=('best_val_top1','std'),
    )
    print('\nPER CONFIG (require 3 seeds for final claims):')
    print(grouped.to_string(float_format=lambda v: f'{v:.3f}'))
    print('\nSaved:', out)
    pairs = df.pivot_table(index=['variant','seed'],columns='stem',values='best_val_top1')
    if 1 in pairs.columns and 2 in pairs.columns:
        pairs['delta_1_minus_2'] = pairs[1] - pairs[2]
        print('\nPAIRED STEM DIFFERENCES:')
        print(pairs.dropna().to_string(float_format=lambda v:f'{v:.3f}'))


if __name__ == '__main__':
    main()
