#!/usr/bin/env python3
"""Standalone ResNet training runner using the same main.py as Proposed Tiny.

Usage: python run_resnet.py --repo /content/Proposed_exp --root ... --seed 42 --epochs 75
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
import uuid
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True)
    p.add_argument('--root',default='/content/drive/MyDrive/convnext_repro')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--epochs',type=int,default=75)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--data-path',default='/content/cifar_data')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--update-freq',type=int,default=4)
    p.add_argument('--lr',type=float,default=0.004)
    p.add_argument('--drop-path',type=float,default=0.1)
    p.add_argument('--project',default='convnext-cifar100-repro')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    repo=Path(args.repo).resolve()
    root=Path(args.root).resolve()
    assert (repo/'main.py').is_file()
    assert (repo/'models/matched_resnet.py').is_file(),'Run prepare_resnet.py first'
    match=json.loads((repo/'resnet_match.json').read_text())
    assert abs(match['relative_difference']) <=.05
    split_file=root/'splits/cifar100_45k_5k_seed2026.npz'
    assert split_file.exists(),split_file
    with np.load(split_file) as data:
        assert len(data['train_idx'])==45000 and len(data['val_idx'])==5000
    assert 0<=args.warmup<args.epochs
    run_id=f'resnet18_matched_seed{args.seed}_{args.epochs}ep'
    run_dir=root/'outputs'/run_id
    run_dir.mkdir(parents=True,exist_ok=True)
    tb_dir=root/'tb'/run_id
    tb_dir.mkdir(parents=True,exist_ok=True)
    config={**vars(args),'model':'resnet18_matched','run_id':run_id,
            'split_sha256':hashlib.sha256(split_file.read_bytes()).hexdigest(),
            'model_match':match,'created_at_utc':datetime.now(timezone.utc).isoformat()}
    config_file=run_dir/'run_config.json'
    if config_file.exists():
        previous=json.loads(config_file.read_text())
        for field in ('seed','epochs','warmup','batch_size','update_freq','lr','drop_path','split_sha256','model_match'):
            assert config[field]==previous[field],f'Configuration changed on resume: {field}'
    else:config_file.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
    final_ckpt=run_dir/f'checkpoint-{args.epochs-1}.pth'
    if final_ckpt.exists() and (run_dir/'log.txt').exists():
        records=[json.loads(line) for line in (run_dir/'log.txt').read_text().splitlines() if line.strip()]
        if any(int(r.get('epoch',-1))==args.epochs-1 for r in records):
            print('ALREADY COMPLETE:',run_id,flush=True)
            return

    (run_dir/'resnet_match.json').write_text(json.dumps(match,indent=2)+'\n')
    (run_dir/'matched_resnet.py').write_text((repo/'models/matched_resnet.py').read_text())
    for name,command in [
        ('environment.txt',[sys.executable,'-m','pip','freeze']),
        ('original_commit.txt',['git','rev-parse','HEAD']),
        ('code_changes.patch',['git','diff','--binary']),
    ]:
        print(f'PREPARE START: {name}', flush=True)
        proc=subprocess.run(
            command,
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        )
        (run_dir/name).write_text(proc.stdout)
        print(f'PREPARE DONE: {name}', flush=True)
    cmd=[sys.executable,'-u','main.py','--model','resnet18_matched',
         '--data_set','CIFAR100','--input_size','32','--stem_patch_size','1',
         '--split_file',str(split_file),'--eval_split','val',
         '--batch_size',str(args.batch_size),'--update_freq',str(args.update_freq),
         '--lr',str(args.lr),'--drop_path',str(args.drop_path),
         '--epochs',str(args.epochs),'--warmup_epochs',str(args.warmup),
         '--seed',str(args.seed),'--model_ema','true','--model_ema_eval','true',
         '--use_amp','true','--num_workers','2','--data_path',args.data_path,
         '--output_dir',str(run_dir),'--log_dir',str(tb_dir),
         '--save_ckpt_freq','1','--save_ckpt_num','2',
         '--enable_wandb','true','--project',args.project,'--wandb_ckpt','false']
    print('RUN:',run_id,flush=True)
    print('COMMAND:',' '.join(cmd),flush=True)
    if args.dry_run:return
    env=os.environ.copy()
    env.pop('WANDB_SERVICE',None)
    env['WANDB_MODE'] = 'offline'
    (root/'wandb_offline').mkdir(parents=True, exist_ok=True)
    env.update(WANDB_RUN_ID=uuid.uuid4().hex[:12],WANDB_RESUME='never',
               WANDB_RUN_GROUP=run_id,WANDB_NAME=run_id,WANDB_DIR=str(root/'wandb_offline'))
    with (run_dir/'console.log').open('a',encoding='utf-8') as log:
        proc=subprocess.Popen(cmd,cwd=repo,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line)
            return_code=proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait(timeout=15)
            print('Interrupted; repeat same command to auto-resume')
            raise
    if return_code:
        raise SystemExit(f'Training failed (exit={return_code}); see {run_dir}/console.log')
    print('FINISHED:',run_id,flush=True)


if __name__=='__main__': main()
