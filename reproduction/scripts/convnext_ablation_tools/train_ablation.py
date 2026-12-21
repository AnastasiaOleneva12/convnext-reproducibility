#!/usr/bin/env python3
"""Reproducible, crash-resumable, script-based CIFAR100 Proposed Tiny ablations.

Usage:
  python -u train_ablation.py --repo /content/Proposed_exp --root ... \
    --variant no_saca_no_grn --stem 1 --seed 42 --epochs 75 --warmup 5

For full (unchanged) Proposed Tiny use existing 9 runs; do not retrain.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import numpy as np

MODELS = {
    'no_saca_no_grn': 'proposed_tiny_no_saca_no_grn',
    'no_saca': 'proposed_tiny_no_saca',
    'no_grn': 'proposed_tiny_no_grn',
    'k2s1': 'proposed_tiny_k2s1',
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--root', default='/content/drive/MyDrive/convnext_repro')
    p.add_argument('--data-path', default='/content/cifar_data')
    p.add_argument('--variant', required=True, choices=list(MODELS))
    p.add_argument('--stem', type=int, choices=[1, 2], default=1)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, default=75)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--update-freq', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.004)
    p.add_argument('--drop-path', type=float, default=0.1)
    p.add_argument('--project', default='convnext-cifar100-repro')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    assert args.epochs >= 2 and 0 <= args.warmup < args.epochs
    if args.variant == 'k2s1':
        assert args.stem == 1, 'k2s1 uses --stem 1; factory changes only kernel'

    repo = Path(args.repo).resolve()
    root = Path(args.root).resolve()
    split_file = root / 'splits' / 'cifar100_45k_5k_seed2026.npz'
    assert (repo / 'main.py').is_file()
    assert (repo / 'models' / 'ProposedAblations.py').is_file(), 'Run prepare_ablations.py'
    assert 'import models.ProposedAblations' in (repo / 'main.py').read_text()
    assert split_file.exists(), split_file
    with np.load(split_file) as spl:
        assert len(spl['train_idx']) == 45000 and len(spl['val_idx']) == 5000

    model_name = MODELS[args.variant]
    if args.variant == 'k2s1':
        run_id = f'{model_name}_seed{args.seed}_{args.epochs}ep'
    else:
        run_id = f'{model_name}_stem{args.stem}_seed{args.seed}_{args.epochs}ep'
    run_dir = root / 'outputs' / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = root / 'tb' / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    wandb_dir = root / 'wandb_offline'
    wandb_dir.mkdir(parents=True, exist_ok=True)

    # Source file hash is part of the experiment identity: avoid silent source drift.
    factory_sha = hashlib.sha256((repo / 'models' / 'ProposedAblations.py').read_bytes()).hexdigest()
    cfg = {
        'model': model_name, 'variant': args.variant, 'stem': args.stem,
        'seed': args.seed, 'epochs': args.epochs, 'warmup': args.warmup,
        'batch_size': args.batch_size, 'update_freq': args.update_freq,
        'lr': args.lr, 'drop_path': args.drop_path, 'ema': True, 'amp': True,
        'data_set': 'CIFAR100', 'train_size': 45000, 'validation_size': 5000,
        'test_used_during_training': False,
        'split_sha256': hashlib.sha256(split_file.read_bytes()).hexdigest(),
        'model_source_sha256': factory_sha,
        'run_id': run_id,
    }
    cfg_path = run_dir / 'run_config.json'
    if cfg_path.exists():
        previous = json.loads(cfg_path.read_text())
        for k, v in cfg.items():
            assert previous.get(k) == v, f'Cannot resume with changed {k}: {previous.get(k)} != {v}'
    else:
        cfg['created_at_utc'] = datetime.now(timezone.utc).isoformat()
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n')

    saved_log = run_dir / 'log.txt'
    if saved_log.is_file() and (run_dir / 'checkpoint-best.pth').is_file():
        completed = {int(d['epoch']) for line in saved_log.read_text().splitlines()
                     if line.strip() for d in [json.loads(line)] if 'epoch' in d}
        if set(range(args.epochs)).issubset(completed):
            print('ALREADY COMPLETE:', run_id, flush=True)
            return

    cmd = [sys.executable, '-u', 'main.py',
           '--model', model_name, '--data_set', 'CIFAR100',
           '--input_size', '32', '--stem_patch_size', str(args.stem),
           '--split_file', str(split_file), '--eval_split', 'val',
           '--batch_size', str(args.batch_size), '--update_freq', str(args.update_freq),
           '--lr', str(args.lr), '--drop_path', str(args.drop_path),
           '--epochs', str(args.epochs), '--warmup_epochs', str(args.warmup),
           '--seed', str(args.seed), '--model_ema', 'true', '--model_ema_eval', 'true',
           '--use_amp', 'true', '--num_workers', '2', '--data_path', str(args.data_path),
           '--output_dir', str(run_dir), '--log_dir', str(log_dir),
           '--save_ckpt_freq', '1', '--save_ckpt_num', '2',
           '--enable_wandb', 'true', '--project', args.project, '--wandb_ckpt', 'false']

    print('RUN:', run_id, flush=True)
    print('COMMAND:', ' '.join(cmd), flush=True)
    if args.dry_run:
        return
    print('STAGE: recording metadata', flush=True)
    metadata = {
        'environment.txt': [sys.executable, '-m', 'pip', 'freeze'],
        'original_commit.txt': ['git', 'rev-parse', 'HEAD'],
        'code_changes.patch': ['git', 'diff', '--binary'],
    }
    for fn, command in metadata.items():
        print('  metadata:', fn, flush=True)
        try:
            result = subprocess.run(command, cwd=repo, capture_output=True,
                                    text=True, timeout=90, check=True)
            (run_dir / fn).write_text(result.stdout)
        except (subprocess.SubprocessError, OSError) as ex:
            (run_dir / f'{fn}.error.txt').write_text(str(ex))
            print('  WARNING: metadata command failed:', ex, flush=True)
    shutil.copy2(repo / 'models' / 'ProposedAblations.py', run_dir / 'ProposedAblations.py')
    shutil.copy2(Path(__file__), run_dir / 'train_ablation.py')
    print('STAGE: starting model training', flush=True)

    env = os.environ.copy()
    env.pop('WANDB_SERVICE', None)
    env.update(WANDB_MODE='offline', WANDB_DIR=str(wandb_dir),
               WANDB_RUN_ID=uuid.uuid4().hex[:12], WANDB_RESUME='never',
               WANDB_RUN_GROUP=run_id, WANDB_NAME=run_id, PYTHONUNBUFFERED='1')

    # Avoid network/Drive flush overhead every ten batches; store a local copy
    # while streaming stdout, then append it to the persistent Drive log in finally.
    local_console_dir = Path('/content/ablation_console')
    local_console_dir.mkdir(exist_ok=True, parents=True)
    local_log = local_console_dir / f'{run_id}.txt'
    process = None
    try:
        with local_log.open('w', encoding='utf-8') as out:
            process = subprocess.Popen(cmd, cwd=repo, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end='', flush=True)
                out.write(line)
            exit_code = process.wait()
    except KeyboardInterrupt:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
        print('INTERRUPTED: re-run identical command to auto-resume.', flush=True)
        raise
    finally:
        if local_log.exists():
            with (run_dir / 'console.log').open('a', encoding='utf-8') as persistent:
                persistent.write(local_log.read_text(encoding='utf-8'))
            print('Saved console.log to Drive', flush=True)
    if exit_code:
        raise SystemExit(f'Training failed, exit={exit_code}; inspect {run_dir}/console.log')
    print('FINISHED:', run_id, flush=True)


if __name__ == '__main__':
    main()
