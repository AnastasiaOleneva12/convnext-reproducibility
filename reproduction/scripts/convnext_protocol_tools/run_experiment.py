#!/usr/bin/env python3
"""Run one controlled experiment as a standalone Python process with W&B and Drive logs.

Usage example:
python run_experiment.py --repo /content/Proposed_exp --model proposed_tiny --stem 1 --seed 42 --epochs 75
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True)
    p.add_argument('--model',choices=['proposed_tiny','proposed_base'],default='proposed_tiny')
    p.add_argument('--stem',type=int,choices=[1,2],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--epochs',type=int,default=75)
    p.add_argument('--warmup',type=int,default=None)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--update-freq',type=int,default=4)
    p.add_argument('--drop-path',type=float,default=0.1)
    p.add_argument('--lr',type=float,default=0.004)
    p.add_argument('--project',default='convnext-cifar100-repro')
    p.add_argument('--root',default='/content/drive/MyDrive/convnext_repro')
    p.add_argument('--data-path',default='/content/cifar_data')
    p.add_argument('--split-file',default=None)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    repo=Path(args.repo)
    root=Path(args.root)
    split_file=Path(args.split_file or root/'splits/cifar100_45k_5k_seed2026.npz')
    assert (repo/'main.py').is_file()
    assert split_file.exists(),f'Missing fixed split: {split_file}'
    with np.load(split_file) as f:
        assert len(f['train_idx'])==45000 and len(f['val_idx'])==5000
    warmup=args.warmup if args.warmup is not None else max(1,round(args.epochs/15))
    assert 0 <= warmup < args.epochs
    run_id=f'{args.model}_stem{args.stem}_seed{args.seed}_{args.epochs}ep'
    run_dir=root/'outputs'/run_id
    run_dir.mkdir(parents=True,exist_ok=True)
    logs_dir=root/'tb'/run_id
    logs_dir.mkdir(parents=True,exist_ok=True)
    config={**vars(args),'warmup':warmup,'run_id':run_id,'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'split_sha256':hashlib.sha256(split_file.read_bytes()).hexdigest()}
    config_path=run_dir/'run_config.json'
    # Only overwrite the run config on first launch, preserving an original record on resume.
    if not config_path.exists():
        config_path.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
    else:
        prior=json.loads(config_path.read_text())
        for key in ('model','stem','seed','epochs','warmup','batch_size','update_freq','drop_path','lr','split_sha256'):
            if prior[key]!=config[key]:
                raise ValueError(f'Config changed on resume: {key}: {prior[key]} -> {config[key]}')
    freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True)
    (run_dir/'environment.txt').write_text(freeze.stdout)
    diff=subprocess.run(['git','diff','--binary'],cwd=repo,capture_output=True,text=True,check=True)
    (run_dir/'code_changes.patch').write_text(diff.stdout)
    commit=subprocess.run(['git','rev-parse','HEAD'],cwd=repo,capture_output=True,text=True,check=True)
    (run_dir/'original_commit.txt').write_text(commit.stdout)
    cmd=[sys.executable,'-u','main.py',
         '--model',args.model,'--data_set','CIFAR100','--input_size','32',
         '--stem_patch_size',str(args.stem),'--split_file',str(split_file),'--eval_split','val',
         '--batch_size',str(args.batch_size),'--update_freq',str(args.update_freq),
         '--lr',str(args.lr),'--drop_path',str(args.drop_path),'--epochs',str(args.epochs),
         '--warmup_epochs',str(warmup),'--seed',str(args.seed),
         '--model_ema','true','--model_ema_eval','true','--use_amp','true',
         '--num_workers','2','--data_path',args.data_path,
         '--output_dir',str(run_dir),'--log_dir',str(logs_dir),
         '--save_ckpt_freq','1','--save_ckpt_num','2',
         '--enable_wandb','true','--project',args.project,'--wandb_ckpt','false']
    # Skip a run that has already completed all requested epochs.
    last_ckpt = run_dir / f'checkpoint-{args.epochs - 1}.pth'
    log_path = run_dir / 'log.txt'

    if last_ckpt.exists() and log_path.exists():
        records = [
            json.loads(line)
            for line in log_path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        if any(row.get('epoch') == args.epochs - 1 for row in records):
            print(f'ALREADY COMPLETE: {run_id}')
            return

    print('RUN:',run_id,flush=True)
    print('COMMAND:', ' '.join(cmd),flush=True)
    if args.dry_run:
        return
    env=os.environ.copy()
    import uuid
    env.pop('WANDB_SERVICE', None)
    env['WANDB_RUN_ID'] = uuid.uuid4().hex[:12]
    env['WANDB_RESUME'] = 'never'
    env['WANDB_RUN_GROUP'] = run_id
    env['WANDB_NAME'] = run_id
    env['WANDB_DIR']='/content'
    console=run_dir/'console.log'
    try:
        with console.open('a',encoding='utf-8') as out:
            process=subprocess.Popen(cmd,cwd=repo,env=env,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True)
                out.write(line)
                out.flush()
            code=process.wait()
    except KeyboardInterrupt:
        process.terminate()
        print('Interrupted; resume by running the same command again.',file=sys.stderr)
        raise
    if code:
        raise SystemExit(f'Training subprocess exit code={code}; see {console}')
    print('FINISHED:',run_id)

if __name__=='__main__':
    main()
