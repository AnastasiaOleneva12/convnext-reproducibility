#!/usr/bin/env python3
"""Patch the author's Proposed repository for a controlled CIFAR-100 protocol.

Run on a fresh clone, or on an already working compatible copy. Idempotent.
Preserves author's original repository elsewhere; changes are tracked by git diff.
"""
import argparse
from pathlib import Path
import re
import py_compile


def modify(path, transform):
    original = path.read_text(encoding='utf-8')
    changed = transform(original)
    if changed != original:
        path.write_text(changed, encoding='utf-8')
        print('UPDATED',path)
    else:
        print('UNCHANGED',path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    args = parser.parse_args()
    root = Path(args.repo)
    for f in ['main.py','datasets.py','utils.py','optim_factory.py','models/Proposed.py']:
        assert (root/f).exists(), f'Missing {root/f}'

    # Old timm optim imports are absent in modern timm. AdamW uses torch.optim.
    def fix_optim(s):
        return re.sub(r'^from timm\.optim\.[^\n]+\n', '', s, flags=re.M)
    modify(root/'optim_factory.py',fix_optim)

    def fix_utils(s):
        s=s.replace('from torch._six import inf', 'from math import inf')
        s=s.replace("torch.load(args.resume, map_location='cpu')",
                    "torch.load(args.resume, map_location='cpu', weights_only=False)")
        # The following two strings are used in utils.WandbLogger.
        s=s.replace("elif 'test' in k:", "elif 'val' in k:")
        s=s.replace("f'Global Test/{k}'", "f'Global Validation/{k}'")
        s=s.replace("'Global Test/*'", "'Global Validation/*'")
        return s
    modify(root/'utils.py',fix_utils)

    def fix_model(s):
        old='head_init_scale=1., input_size=64'
        new='head_init_scale=1., input_size=64, stem_patch_size=None'
        if old in s and 'stem_patch_size=None' not in s:
            s=s.replace(old,new,1)
        assert 'stem_patch_size=None' in s, 'Cannot add stem_patch_size argument'
        marker='        stem = nn.Sequential('
        if 'if stem_patch_size is not None:' not in s:
            assert marker in s
            s=s.replace(marker,
                '        if stem_patch_size is not None:\n'
                '            assert stem_patch_size in (1, 2)\n'
                '            patch = stem_patch_size\n'
                +marker,1)
        for factory in ('proposed_tiny','proposed_base'):
            header=f'def {factory}(pretrained=False, **kwargs):'
            assert header in s, f'Factory {factory} missing'
            # Additional compatibility arguments supplied by new timm versions.
            n=s.index(header)+len(header)
            body=s[n:s.find('\n\n',n) if '\n\n' in s[n:] else len(s)]
            if 'pretrained_cfg' not in body:
                s=s.replace(header, header+"\n    for _compat_key in ('pretrained_cfg', 'pretrained_cfg_overlay', 'cache_dir'):\n        kwargs.pop(_compat_key, None)",1)
        return s
    modify(root/'models/Proposed.py',fix_model)

    def fix_datasets(s):
        if 'from torch.utils.data import Subset' not in s:
            s='import numpy as np\nfrom torch.utils.data import Subset\n'+s
        old="""    elif args.data_set == 'CIFAR100':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform, download=True)
        nb_classes = 100"""
        new="""    elif args.data_set == 'CIFAR100':
        nb_classes = 100
        if not args.split_file:
            raise ValueError('Specify --split_file for the reproducible CIFAR-100 split')
        if not os.path.isfile(args.split_file):
            raise FileNotFoundError(args.split_file)
        with np.load(args.split_file) as split:
            train_idx = split['train_idx']
            val_idx = split['val_idx']
        assert len(train_idx) == 45000 and len(val_idx) == 5000
        if is_train:
            full = datasets.CIFAR100(args.data_path, train=True, transform=transform, download=True)
            dataset = Subset(full, train_idx.tolist())
        elif args.eval_split == 'val':
            full = datasets.CIFAR100(args.data_path, train=True, transform=transform, download=True)
            dataset = Subset(full, val_idx.tolist())
        else:
            assert args.eval_split == 'test'
            dataset = datasets.CIFAR100(args.data_path, train=False, transform=transform, download=True)"""
        if 'Specify --split_file for the reproducible' not in s:
            assert old in s,'CIFAR100 branch has an unfamiliar format; stopped to avoid damaging it'
            s=s.replace(old,new,1)
        return s
    modify(root/'datasets.py',fix_datasets)

    def fix_main(s):
        if "'--stem_patch_size'" not in s:
            anchor="    parser.add_argument('--input_size', default=32, type=int,"
            assert anchor in s
            s=s.replace(anchor,"    parser.add_argument('--stem_patch_size', type=int, choices=[1, 2], default=1)\n"+anchor,1)
        if "'--split_file'" not in s:
            anchor='    # Dataset parameters'
            assert anchor in s
            s=s.replace(anchor,
              "    parser.add_argument('--split_file', type=str, default='')\n"
              "    parser.add_argument('--eval_split', type=str, choices=['val','test'], default='val')\n"+anchor,1)
        # Add model kwargs; ensure no duplicates when patch1 already passed input_size.
        model_block = re.search(r'(    model = create_model\(\n)(.*?)(\n\s*\))',s,re.S)
        assert model_block,'Could not locate model = create_model(...) block'
        body=model_block.group(2)
        body = re.sub(r'^[ \t]*(?:input_size=args\.input_size|stem_patch_size=args\.stem_patch_size),[ \t]*(?:\n|$)', '', body, flags=re.M)
        body=body.rstrip()+"\n        input_size=args.input_size,\n        stem_patch_size=args.stem_patch_size,"
        s=s[:model_block.start(2)]+body+s[model_block.end(2):]
        # Store validation metrics under 'val_*', not 'test_*'.
        s=s.replace("f'test_{k}_ema'", "f'val_{k}_ema'")
        s=s.replace("f'test_{k}'", "f'val_{k}'")
        for k in ('acc1','acc5','loss','acc1_ema'):
            s=s.replace(f'test_{k}=',f'val_{k}=')
        # Previous best must be restored on resume, otherwise a weaker model could overwrite it.
        anchor="    print(\"Start training for %d epochs\" % args.epochs)"
        patch="""    # Restore historical best validation scores after resume.
    if args.start_epoch > 0 and args.output_dir:
        past_log = Path(args.output_dir) / 'log.txt'
        if past_log.exists():
            for line in past_log.read_text(encoding='utf-8').splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row.get('epoch'), int) and row['epoch'] < args.start_epoch:
                    max_accuracy = max(max_accuracy, float(row.get('val_acc1', 0)))
                    if args.model_ema and args.model_ema_eval:
                        max_accuracy_ema = max(max_accuracy_ema, float(row.get('val_acc1_ema', 0)))
            print('Restored best val accuracy:', max_accuracy)
"""
        if 'Restore historical best validation scores after resume' not in s:
            assert anchor in s
            s=s.replace(anchor,patch+anchor,1)
        # In eval mode, don't rely on accidental use of test for checkpoint selection.
        return s
    modify(root/'main.py',fix_main)
    for f in ['main.py','datasets.py','utils.py','optim_factory.py','models/Proposed.py']:
        py_compile.compile(str(root/f),doraise=True)
    print('OK: protocol prepared and Python files compile.')
    print('IMPORTANT: compare stem/kernel, train/val sizes, and checkpoint resume in a smoke test before long jobs.')

if __name__=='__main__':
    main()
