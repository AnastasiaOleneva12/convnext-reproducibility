"""Independent ablations of the author's Proposed Tiny architecture.

Insert with `import models.ProposedAblations` in main.py after importing models.Proposed.
Existing Proposed.py, proposed_tiny registration and existing checkpoints stay unchanged.
"""

import torch
from torch import nn
from timm.models.registry import register_model
from .Proposed import Conv2NeXt, GRN
from .CoordAttention import mixSACA


def _build(*, use_saca=True, use_grn=True, stem2_stride1=False, **kwargs):
    for unused in ('pretrained_cfg', 'pretrained_cfg_overlay', 'cache_dir'):
        kwargs.pop(unused, None)
    # Importantly instantiate the exact same full graph and initialize it FIRST.
    # Then remove selected modules. This keeps the other pretrained=False weights
    # initialized in the same order for the same seed.
    model = Conv2NeXt(
        depths=[3, 3, 6, 3], dims=[96, 96, 192, 192], **kwargs
    )
    n_saca = 0
    n_grn = 0
    if not use_saca:
        for layer in model.downsample_layers:
            for index, module in enumerate(layer):
                if isinstance(module, mixSACA):
                    layer[index] = nn.Identity()
                    n_saca += 1
        assert n_saca == 2, f'Expected two mixSACA modules; got {n_saca}'
    if not use_grn:
        for stage in model.stages:
            for block in stage:
                assert isinstance(block.grn, GRN), 'Expected author GRN in every block'
                block.grn = nn.Identity()
                n_grn += 1
        assert n_grn == 15, f'Expected 15 GRN modules; got {n_grn}'
    if stem2_stride1:
        # Controlled stem test: change kernel ONLY, keeping stride=1 and H,W=32.
        # Same padding (asymmetric for even kernels) guarantees identical output size.
        conv = model.downsample_layers[0][0]
        assert isinstance(conv, nn.Conv2d)
        assert conv.kernel_size == (1, 1) and conv.stride == (1, 1), (
            'k2s1 requires --stem_patch_size 1', conv
        )
        new_conv = nn.Conv2d(conv.in_channels, conv.out_channels,
                             kernel_size=2, stride=1, padding='same', bias=conv.bias is not None)
        nn.init.trunc_normal_(new_conv.weight, std=0.02)
        if new_conv.bias is not None:
            nn.init.constant_(new_conv.bias, 0.)
        model.downsample_layers[0][0] = new_conv
    return model


@register_model
def proposed_tiny_no_saca_no_grn(pretrained=False, **kwargs):
    return _build(use_saca=False, use_grn=False, **kwargs)


@register_model
def proposed_tiny_no_saca(pretrained=False, **kwargs):
    return _build(use_saca=False, use_grn=True, **kwargs)


@register_model
def proposed_tiny_no_grn(pretrained=False, **kwargs):
    return _build(use_saca=True, use_grn=False, **kwargs)


@register_model
def proposed_tiny_k2s1(pretrained=False, **kwargs):
    return _build(use_saca=True, use_grn=True, stem2_stride1=True, **kwargs)
