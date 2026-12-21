#!/usr/bin/env python3
"""Model-only smoke: confirms which modules are disabled and that forward works."""
import argparse
import sys
from pathlib import Path
import torch
from torch import nn
from timm import create_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    args = p.parse_args()
    repo = str(Path(args.repo).resolve())
    sys.path.insert(0, repo)
    import models.ProposedAblations  # noqa: F401
    import models.Proposed  # noqa: F401
    from models.Proposed import GRN
    from models.CoordAttention import mixSACA

    torch.set_num_threads(min(torch.get_num_threads(), 2))
    variants = [
        ('proposed_tiny', 1, 2, 15),
        ('proposed_tiny_no_saca_no_grn', 1, 0, 0),
        ('proposed_tiny_no_saca_no_grn', 2, 0, 0),
        ('proposed_tiny_no_saca', 1, 0, 15),
        ('proposed_tiny_no_grn', 1, 2, 0),
        ('proposed_tiny_k2s1', 1, 2, 15),
    ]
    for name, stem, expected_saca, expected_grn in variants:
        print(f'CHECK: {name}, stem={stem}', flush=True)
        torch.manual_seed(42)
        model = create_model(name, pretrained=False, num_classes=100,
                             input_size=32, stem_patch_size=stem, drop_path_rate=0.1)
        n_saca = sum(isinstance(m, mixSACA) for m in model.modules())
        n_grn = sum(isinstance(m, GRN) for m in model.modules())
        assert n_saca == expected_saca and n_grn == expected_grn, (
            name, n_saca, n_grn
        )
        conv = model.downsample_layers[0][0]
        with torch.no_grad():
            x = torch.zeros(1, 3, 32, 32)
            z = model.downsample_layers[0](x)
            y = model.eval()(x)
        expected_hw = 16 if stem == 2 else 32
        assert z.shape[-2:] == (expected_hw, expected_hw), z.shape
        assert y.shape == (1, 100), y.shape
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'  OK: params={n_params:,}, stem={conv.kernel_size}/{conv.stride}, '
              f'feature_HW={z.shape[-2:]}, SACA={n_saca}, GRN={n_grn}', flush=True)
    print('ALL MODEL TESTS PASSED.', flush=True)


if __name__ == '__main__':
    main()
