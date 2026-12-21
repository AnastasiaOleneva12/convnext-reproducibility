#!/usr/bin/env python3
"""Safely register ablation model factories in a pre-patched Proposed repository."""
import argparse
import py_compile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    args = p.parse_args()
    repo = Path(args.repo).resolve()
    main_path = repo / 'main.py'
    model_path = repo / 'models' / 'Proposed.py'
    assert main_path.is_file() and model_path.is_file(), 'Missing author repo'
    # Ensure previous 45k/5k protocol patch is present. Do not silently start
    # an uncorrected evaluation where checkpoints are chosen on CIFAR test.
    main_txt = main_path.read_text(encoding='utf-8')
    assert '--split_file' in main_txt and '--eval_split' in main_txt, (
        'Run convnext_protocol_tools/prepare_protocol.py first'
    )
    assert 'stem_patch_size=args.stem_patch_size' in main_txt, (
        'Missing stem override; run prepare_protocol.py first'
    )
    dest = repo / 'models' / 'ProposedAblations.py'
    source = Path(__file__).with_name('ProposedAblations.py').read_text(encoding='utf-8')
    # Idempotent: don't overwrite a manually modified registry. This forces
    # explicit review rather than corrupting a running experiment's model code.
    if dest.exists():
        assert dest.read_text(encoding='utf-8') == source, (
            f'{dest} exists but differs. Review / back it up before replacing.'
        )
        print('Existing ablation model source unchanged:', dest, flush=True)
    else:
        dest.write_text(source, encoding='utf-8')
        print('Installed:', dest, flush=True)
    declaration = 'import models.ProposedAblations'
    if declaration not in main_txt:
        anchor = 'import models.Proposed'
        assert main_txt.count(anchor) >= 1, 'Could not locate author model import'
        main_txt = main_txt.replace(anchor, anchor + '\n' + declaration, 1)
        main_path.write_text(main_txt, encoding='utf-8')
        print('Registered ablation models in main.py', flush=True)
    else:
        print('Model import already present', flush=True)
    py_compile.compile(str(main_path), doraise=True)
    py_compile.compile(str(dest), doraise=True)
    print('READY: original proposed_tiny, ResNet and their checkpoints are untouched.', flush=True)


if __name__ == '__main__':
    main()
