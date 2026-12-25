# Reproducibility Study: ConvNeXt for Small-Size Image Classification

This folder contains a **reduced-compute reproducibility study** of
*Enhancing ConvNeXt for Efficient Small-Size Image Classification* (Feng et al., 2025).

- Original source: <https://github.com/southerly7/Proposed>
- Upstream revision: `0c57846d62c25ac548d7810d425f00b9299a8e54`
- Training and evaluation commands: **[REPRODUCE.md](REPRODUCE.md)**
- Experiment decisions and departures from the pre-registration: **[DECISIONS.md](DECISIONS.md)**

## Final deliverables

- **[Final scientific report (PDF)](report/report.pdf)** (Russian, user-approved version); [earlier XeLaTeX draft](report/main.tex) is retained for reference and may differ slightly from this PDF.
- **[Original pre-registration](DL1_Pre_registration.pdf)** (Russian).
- **[Final defense slides (PDF)](presentation/convnext_defense.pdf)** (Russian, HSE template); the [editable PowerPoint draft](presentation/convnext_defense.pptx) is retained from the previous version and may differ slightly from the supplied PDF.
- **[Seven-minute presentation script](presentation/speech_7min.md)** (Russian; also provided as [Word](presentation/speech_7min.docx)).
- **[Research decision log](DECISIONS.md)** (Russian): 14 decisions, changes from pre-registration, limitations.

The independent **clean-Colab smoke test** passed on the recorded commit
`f637cbb696a41bbd97e80534b6af1e2311d65e80` (10/10 architectures,
4/4 runner checks, one training step and validation inference); see
[`metadata/clean_smoke_result.json`](metadata/clean_smoke_result.json).
This did not involve retraining the full 30-run series or reinstalling
all pinned historical CUDA packages from scratch.

## Research questions and scope

We investigate (1) whether preserving early spatial resolution improves
CIFAR-100 classification, (2) how SACA and GRN contribute, (3) kernel size versus
stride, and (4) comparison against a parameter-matched ResNet-18. We also audit
the validation/test protocol and EMA behavior.

**Not a numerical reproduction of the paper's 85.16% result:** the original
Base/300-epoch experiment was not completed. Instead, we ran 10 configurations
of an approximately 0.95M-parameter Proposed Tiny and a matched ResNet over
75 epochs and three seeds each. These results cannot directly establish whether
the paper's Base-model Top-1 accuracy is reproducible.

## Protocol

| Item | Setting |
|---|---|
| Data | CIFAR-100, RGB 32x32, 100 classes |
| Train / validation / test | 45,000 / 5,000 / 10,000 |
| Validation split | Stratified official training data, saved seed 2026 split |
| Test protocol | Held out for evaluation; checkpoint selected using validation |
| Seeds | 42, 43, 44 for each configuration |
| Training | 75 epochs, 5 warmup epochs |
| Optimizer | AdamW, LR 0.004, weight decay 0.05 |
| Batch size | 64, accumulation 4 (effective batch 256 per single GPU) |
| Regularization | DropPath 0.1; other augmentation settings inherited from saved `code/main.py` |
| Mixed precision / EMA | AMP and EMA enabled during training; reported Top-1 uses **live** model weights, not EMA |
| Runs | 30 = 10 configurations x 3 seeds |

The exact per-run arguments are stored under `configs/runs/`; source changes,
original upstream revision and recorded library versions are under `metadata/`.

## Main results

**CIFAR-100 test**, Top-1 / Top-5 in percent; mean +/- *sample* standard
deviation across 3 seeds:

| Model | Parameters | Top-1 | Top-5 |
|---|---:|---:|---:|
| Proposed Tiny, 1x1 / stride 1 | 951,618 | 76.133 +/- 0.225 | 94.567 +/- 0.099 |
| Proposed Tiny, 2x2 / stride 2 | 952,482 | 72.470 +/- 0.349 | 93.057 +/- 0.119 |
| Parameter-matched ResNet-18 | 952,870 | 60.937 +/- 0.307 | 87.057 +/- 0.177 |

Original per-seed results: `results/tables/final_test_results.csv`.
Independent checkpoint verification: `results/tables/checkpoint_test_recheck.csv`.
All **nine** re-evaluations matched the recorded Top-1/Top-5 within **0.02
percentage points**. Checkpoint files are *not* included in the Git repository.
The ResNet comparison uses the common protocol rather than independently tuned
hyperparameters or matched FLOPs.

## Ablation study

**Best validation Top-1** in percent, mean +/- sample standard deviation (three
seeds). **These are not test accuracies.**

| Variant | 1x1 / stride 1 | 2x2 / stride 2 |
|---|---:|---:|
| Full Proposed Tiny | 75.893 +/- 0.456 | 72.273 +/- 0.042 |
| Without GRN | 75.260 +/- 0.586 | 72.027 +/- 0.439 |
| Without SACA | 75.567 +/- 0.680 | 71.787 +/- 0.410 |
| Without SACA and GRN | 75.567 +/- 0.530 | 71.687 +/- 0.290 |

In the kernel/stride control, 2x2 / stride 1 achieved **76.107 +/- 0.647%**
(best validation Top-1) compared with **75.893 +/- 0.456%** for 1x1 / stride 1
and **72.273 +/- 0.042%** for 2x2 / stride 2. The results are consistent with
an advantage from retaining early spatial resolution. The 2x2 / stride 1 stem
also uses asymmetric padding; the comparison is not a fully balanced factorial
study, and computational costs differ.

## Recorded compute cost

The summed logged training/evaluation time for the **30 completed runs** is
approximately **28.850 single-GPU hours**. In one ResNet seed-42 run, the first
six epochs were reconstructed from per-epoch timing logs after training resumed
at epoch 6; the remaining 29 runs have complete final timers. This is **not**
total project compute: setup, profiling, failed trials and debugging are not
included. GPU type may differ between sessions; hours are not FLOP-normalized.

- Full Proposed Tiny (both stems; 6 runs): about 7.212 GPU-h.
- SACA/GRN ablations (18 runs): about 16.669 GPU-h.
- Kernel/stride control (3 runs): about 3.967 GPU-h.
- Matched ResNet (3 runs): about 1.003 GPU-h.

Totals may differ by 0.001 GPU-h when summed after rounding component values.

## Contents

| Path | Contents |
|---|---|
| `code/` | Adapted author training code, model factories and ResNet |
| `scripts/` | Model training, ablation aggregation and checkpoint verification |
| `splits/` | Fixed validation partition, hashed in `REPRODUCE.md` |
| `configs/runs/` | Historical configurations of 30 completed runs |
| `logs/` | Archived training metric logs and per-run source metadata |
| `results/tables/` | Historical result tables and checkpoint re-evaluation CSV |
| `results/figures/` | Generated analysis figures |
| `metadata/` | Source revision, environment snapshot, patches, clean-Colab test evidence |
| `report/` | Final PDF and editable LaTeX report |
| `presentation/` | HSE template slides, PDF, speaking notes |
| `DL1_Pre_registration.pdf` | Original registered experimental plan |
| `DECISIONS.md` | Retrospective research decisions in Russian |
| `requirements.txt` | Recorded package versions, **not** a tested one-command installer |

## Reproduction and known limitations

Start with **[REPRODUCE.md](REPRODUCE.md)**. Training runner command lines have
been checked against the scripts' documented arguments; a complete
fresh-environment, end-to-end reproduction of all 30 training runs has **not**
been verified. Original checkpoints are stored outside Git and must be supplied
to repeat their independent test re-evaluation.

Key limits: original full Base model not trained for 300 epochs; standard
4x4/stride-4 stem not compared; Base-to-Tiny scaling not established; FLOPs
and architecture-specific optimizer tuning not measured; most architecture
ablations report validation only; and EMA anomalies were diagnosed on a
limited subset, not established as a defect of the upstream paper.

## AI assistance

ChatGPT (OpenAI) assisted with research planning, code/debugging,
interpretation and documentation. Experimental metrics were produced from
training logs and saved model evaluations.
