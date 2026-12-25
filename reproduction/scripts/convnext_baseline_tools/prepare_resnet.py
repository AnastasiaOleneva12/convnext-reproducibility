#!/usr/bin/env python3
"""Install a parameter-matched CIFAR ResNet-18 next to an already patched Proposed repo.

The original 75-epoch Proposed runs are not modified.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
import shutil
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--template', default=str(Path(__file__).with_name('matched_resnet.py')))
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    assert (repo/'models'/'Proposed.py').is_file(), 'Run prepare_protocol.py first'
    assert 'stem_patch_size=None' in (repo/'models'/'Proposed.py').read_text(), 'Missing protocol patch'
    assert 'stem_patch_size=args.stem_patch_size' in (repo/'main.py').read_text(), 'Missing protocol patch in main.py'

    sys.path.insert(0,str(repo))
    import models.Proposed as proposed
    from timm import create_model
    tiny = create_model('proposed_tiny', pretrained=False, num_classes=100,
                        input_size=32, stem_patch_size=1, drop_path_rate=0.1)
    tiny_params = sum(p.numel() for p in tiny.parameters() if p.requires_grad)
    del tiny

    # Fast closed-form count: CIFAR stem + four stages of 2 BasicBlocks + head.
    def count_params(w, last):
        channels=[w,2*w,4*w,last]
        p=3*w*9+2*w
        prev=w
        for i,ch in enumerate(channels):
            for j in range(2):
                stride=2 if i>0 and j==0 else 1
                p += 9*prev*ch + 9*ch*ch + 4*ch
                if prev!=ch or stride!=1:
                    p += prev*ch + 2*ch
                prev=ch
        return p + 100*prev + 100

    candidates=[]
    for w in range(12,41):
        for last in range(max(4*w,8*w-32),8*w+33):
            p=count_params(w,last)
            candidates.append((abs(p-tiny_params),abs(last-8*w),w,last,p))
    _,_,width,last_width,approx_params=min(candidates)
    err=abs(approx_params-tiny_params)/tiny_params
    if err>.05:
        raise RuntimeError(f'No 5%-matched ResNet found: error {err:.1%}')

    template=Path(args.template).read_text(encoding='utf-8')
    template=re.sub(r'^BASE_WIDTH = \d+\b',f'BASE_WIDTH = {width}',template, flags=re.M)
    template=re.sub(r'^LAST_WIDTH = \d+\b',f'LAST_WIDTH = {last_width}',template,flags=re.M)
    dest=repo/'models'/'matched_resnet.py'
    dest.write_text(template,encoding='utf-8')
    main_py=repo/'main.py'
    s=main_py.read_text(encoding='utf-8')
    if 'import models.matched_resnet' not in s:
        assert 'import models.Proposed' in s
        s=s.replace('import models.Proposed','import models.Proposed\nimport models.matched_resnet',1)
        main_py.write_text(s,encoding='utf-8')

    import importlib
    mr=importlib.import_module('models.matched_resnet')
    resnet=mr.CIFARResNet18(base_width=width,num_classes=100,drop_path_rate=0.1)
    actual=sum(p.numel() for p in resnet.parameters() if p.requires_grad)
    assert actual==approx_params,(actual,approx_params)
    assert abs(actual-tiny_params)/tiny_params <= .05
    with torch.no_grad():
        y=resnet.eval()(torch.zeros(2,3,32,32))
    assert y.shape==(2,100),y.shape
    info={'proposed_tiny_stem1_params':tiny_params,
          'resnet18_matched_params':actual,
          'relative_difference':(actual-tiny_params)/tiny_params,
          'base_width':width, 'last_stage_width':last_width,
          'block_counts':[2,2,2,2],
          'stem':'Conv2d(3, base_width, kernel_size=3, stride=1); no maxpool',
          'regularization':'linear DropPath 0 -> drop_path_rate over eight blocks'}
    (repo/'resnet_match.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
    print('SUCCESS: registered resnet18_matched and verified 2x3x32x32 -> 2x100')


if __name__=='__main__':main()
