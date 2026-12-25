#!/usr/bin/env python3
"""Diagnose EMA/BatchNorm on an existing Proposed Tiny CIFAR-100 run.

Uses ONLY the fixed training and validation splits; never uses CIFAR-100 TEST.
Does not overwrite the training checkpoints.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets as tvdatasets, transforms


def make_model(stem):
    import models.Proposed
    from timm import create_model
    return create_model('proposed_tiny',pretrained=False,num_classes=100,input_size=32,
                        stem_patch_size=stem,drop_path_rate=0.1)


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    n=0; top1=0; top5=0
    for x,y in loader:
        x=x.to(device,non_blocking=True)
        y=y.to(device,non_blocking=True)
        with torch.autocast('cuda',enabled=device.type=='cuda'):
            logits=model(x)
        pred=logits.topk(5,dim=1).indices
        top1+=int((pred[:,0]==y).sum())
        top5+=int((pred==y[:,None]).any(dim=1).sum())
        n+=len(y)
    return {'top1':round(100*top1/n,4),'top5':round(100*top5/n,4),'n':n}


def swap_bn_stats(ema, live):
    em=dict(ema.named_modules()); lm=dict(live.named_modules())
    n=0
    with torch.no_grad():
        for name, source in lm.items():
            if isinstance(source,nn.modules.batchnorm._BatchNorm):
                target=em[name]
                assert isinstance(target,nn.modules.batchnorm._BatchNorm)
                target.running_mean.copy_(source.running_mean)
                target.running_var.copy_(source.running_var)
                target.num_batches_tracked.copy_(source.num_batches_tracked)
                n+=1
    return n


@torch.no_grad()
def recalibrate_bn(ema, calib_loader, device):
    # Only BatchNorm goes into train mode; all other stochastic modules remain disabled.
    ema.eval()
    bn_layers=[m for m in ema.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum=None  # Cumulative average over calibration batches.
        bn.train()
    count=0
    for images, _ in calib_loader:
        images=images.to(device,non_blocking=True)
        with torch.autocast('cuda',enabled=device.type=='cuda'):
            ema(images)
        count+=len(images)
    ema.eval()
    return len(bn_layers),count


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True)
    p.add_argument('--root',default='/content/drive/MyDrive/convnext_repro')
    p.add_argument('--data-path',default='/content/cifar_data')
    p.add_argument('--stem',type=int,default=1,choices=[1,2])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=75)
    p.add_argument('--calib-images',type=int,default=5000)
    p.add_argument('--batch-size',type=int,default=128)
    args=p.parse_args()
    repo=Path(args.repo).resolve()
    sys.path.insert(0,str(repo))
    root=Path(args.root)
    run_name=f'proposed_tiny_stem{args.stem}_seed{args.seed}_{args.epochs}ep'
    source=root/'outputs'/run_name
    checkpoint=source/f'checkpoint-{args.epochs-1}.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Requires last-epoch checkpoint with both model and EMA: {checkpoint}')
    split_file=root/'splits/cifar100_45k_5k_seed2026.npz'
    with np.load(split_file) as npz:
        train_idx=npz['train_idx'].tolist()
        val_idx=npz['val_idx'].tolist()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device,'run:',run_name,flush=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)  # Own trusted checkpoint only
    assert 'model' in state and 'model_ema' in state
    print('Checkpoint epoch:',state['epoch'])
    live=make_model(args.stem)
    live.load_state_dict(state['model'],strict=True)
    ema=make_model(args.stem)
    ema.load_state_dict(state['model_ema'],strict=True)
    live=live.to(device).eval()
    ema=ema.to(device).eval()

    preprocessing=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225)),
    ])
    val_full=tvdatasets.CIFAR100(args.data_path,train=True,transform=preprocessing,download=True)
    val_set=Subset(val_full,val_idx)
    val_loader=DataLoader(val_set,batch_size=args.batch_size,num_workers=2,pin_memory=device.type=='cuda')
    # Calibration uses *training* examples only, without augmentation/mixup.
    train_full=tvdatasets.CIFAR100(args.data_path,train=True,transform=preprocessing,download=True)
    max_images=min(args.calib_images,len(train_idx))
    calib_loader=DataLoader(Subset(train_full,train_idx[:max_images]),
                            batch_size=args.batch_size,num_workers=2,
                            pin_memory=device.type=='cuda')
    scores={}
    tic=time.time()
    scores['live']=accuracy(live,val_loader,device)
    scores['ema_original']=accuracy(ema,val_loader,device)
    print('Live:',scores['live'],'EMA:',scores['ema_original'],flush=True)

    ema_swapped=copy.deepcopy(ema)
    swapped_count=swap_bn_stats(ema_swapped,live)
    scores['ema_with_live_bn_stats']=accuracy(ema_swapped,val_loader,device)
    print('EMA with live BN stats:',scores['ema_with_live_bn_stats'],flush=True)

    ema_recalibrated=copy.deepcopy(ema)
    n_bn,n_seen=recalibrate_bn(ema_recalibrated,calib_loader,device)
    scores['ema_recalibrated_bn']=accuracy(ema_recalibrated,val_loader,device)
    print('EMA with BN recalibration:',scores['ema_recalibrated_bn'],flush=True)
    out={'run':run_name,'checkpoint':str(checkpoint),'checkpoint_epoch':state['epoch'],
         'calibration_images':n_seen,'bn_layers':n_bn,
         'swapped_bn_layers':swapped_count,
         'device':str(device),'seconds':round(time.time()-tic,1),'scores':scores,
         'note':'All results computed on validation subset of CIFAR-100 TRAIN, not TEST.'}
    save_dir=root/'ema_diagnostics'
    save_dir.mkdir(parents=True,exist_ok=True)
    outpath=save_dir/f'{run_name}.json'
    outpath.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print('Saved:',outpath,flush=True)

if __name__=='__main__':main()
