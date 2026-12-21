# Reproducibility Study: ConvNeXt for Small-Size Image Classification

## Overview

This repository contains a scaled reproducibility study of
"Enhancing ConvNeXt for Efficient Small-Size Image Classification".

Original authors' repository:
https://github.com/southerly7/Proposed

Upstream commit:
`0c57846d62c25ac548d7810d425f00b9299a8e54`

The study investigates:
1. The influence of the stem configuration on CIFAR-100 accuracy.
2. The contributions of SACA and GRN.
3. The effect of kernel size versus early downsampling.
4. Comparison with a parameter-matched ResNet-18.
5. Evaluation protocol and EMA-related issues.

## Experimental Protocol

- Dataset: CIFAR-100.
- Training: 45,000 examples.
- Validation: 5,000 examples.
- Test: 10,000 examples.
- Fixed stratified split, seed 2026.
- Training duration: 75 epochs.
- Warmup: 5 epochs.
- Seeds: 42, 43, 44.
- Optimizer: AdamW.
- Main experiments use a scaled Proposed Tiny architecture.
- Total: 30 completed training runs across 10 configurations.

The authors' full Base-model, 300-epoch result was not
directly reproduced. Conclusions are limited to this
scaled experimental setting.

## Main Test Results

| Model | Test Top-1, mean ± std |
|---|---:|
| Proposed Tiny, stem 1×1 / stride 1 | 76.133 ± 0.225% |
| Proposed Tiny, stem 2×2 / stride 2 | 72.470 ± 0.349% |
| Parameter-matched ResNet-18 | 60.937 ± 0.307% |

These results use three seeds per configuration.

## Architecture Ablations

Best validation Top-1 accuracy, mean ± sample std, in %:

| Variant | Stem 1×1, stride 1 | Stem 2×2, stride 2 |
|---|---:|---:|
| Full Proposed Tiny | 75.893 ± 0.456 | 72.273 ± 0.042 |
| Without GRN | 75.260 ± 0.586 | 72.027 ± 0.439 |
| Without SACA | 75.567 ± 0.680 | 71.787 ± 0.410 |
| Without SACA and GRN | 75.567 ± 0.530 | 71.687 ± 0.290 |

These are validation results, not final test-set results.

## Kernel Size vs. Stride

Best validation Top-1 accuracy:

| Kernel | Stride | Resolution after stem | Accuracy |
|---|---|---|---:|
| 1×1 | 1 | 32×32 | 75.893 ± 0.456% |
| 2×2 | 1 | 32×32 | 76.107 ± 0.647% |
| 2×2 | 2 | 16×16 | 72.273 ± 0.042% |

Changing the kernel size while retaining stride 1 produced
only a small difference (+0.21 percentage points).

Changing the stride from 2 to 1 at kernel size 2×2 produced
a much larger difference (+3.83 percentage points).

The results suggest that preserving early spatial resolution
is particularly important in this experimental setting.

The 2×2 / stride 1 configuration uses asymmetric padding,
and the configurations also differ in computational cost.

## Repository Structure

- `code/` — restored authors' code with experimental changes.
- `scripts/` — protocol, ResNet and ablation utilities.
- `splits/` — saved CIFAR-100 train/validation split.
- `configs/runs/` — saved training configurations.
- `logs/` — epoch-level logs for 30 runs.
- `results/tables/` — experiment results and summaries.
- `results/figures/` — plots.
- `metadata/` — upstream commit, environment and code patches.
- `DECISIONS.md` — research decisions and deviations.

## Reproduction

The upstream commit and original code changes are recorded
in `metadata/`.

The Python environment was captured in
`metadata/environment.txt`.

Training was performed using the supplied Python scripts
and Google Colab GPU runtimes.

TODO before release:
- Verify exact pinned dependencies.
- Add tested clean-environment setup commands.
- Add commands reproducing each results table.
- Add runtime and hardware information per configuration.
- Add checkpoint download links where appropriate.

## Limitations

- The study scales the original training setup to Tiny and 75 epochs.
- The matched ResNet uses the same experimental budget, but
  hyperparameters were not independently optimized for ResNet.
- Most architecture ablations were compared on validation data.
- EMA diagnostics were not repeated for all configurations.
- The kernel/stride control changes padding and computational cost.

## AI Assistance

LLM assistance was used during coding, debugging,
experiment planning, analysis and documentation.
All reported experimental metrics come from saved run logs.

## Reproduction Commands

Training commands for all 30 experiments are provided in [REPRODUCE.md](REPRODUCE.md).
