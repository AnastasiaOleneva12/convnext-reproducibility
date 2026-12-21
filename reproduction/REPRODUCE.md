# Reproducing the ConvNeXt Experiments

This document describes the **historical 30-run protocol** and distinguishes
rerunning an experiment from **checking the original saved checkpoints**.
It has been audited against the training runner source and the existing output
structure. A full clean-install GPU reproduction has **not** been performed.

## 1. Working directory, runtime and dependencies

Use a Linux shell (for example Google Colab) with a compatible NVIDIA GPU,
Python and PyTorch/torchvision installation. Do **not** assume that
`pip install -r requirements.txt` will work in an arbitrary environment:
its `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130` entries are specific
to the recorded Colab runtime and may not be available from the default index.
The recorded environment is `metadata/environment.txt`. The last recorded
runtime used Python 3.13, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130,
and timm 1.0.31. Other dependencies must be resolved against the selected
runtime; package installation from scratch remains **unverified**.

Obtain the working branch, then **change into `reproduction/`**. Every path in
the commands below is relative to that directory:

```bash
# Clone only if the project has not already been cloned.
git clone --branch convnext-reproduction-results --single-branch \
  https://github.com/AnastasiaOleneva12/convnext-reproducibility.git
cd convnext-reproducibility/reproduction

export REPO="$(pwd)/code"
export ROOT="/content/convnext_run_artifacts"
export DATA="/content/cifar_data"
export WANDB_MODE=offline

mkdir -p "$ROOT/splits" "$DATA"
cp splits/cifar100_45k_5k_seed2026.npz "$ROOT/splits/"
```

For a **previously cloned** project, simply `cd` into its `reproduction/`
directory before running the `export` commands.

For the **recorded runtime**, this was a practical way to install missing
non-PyTorch packages while keeping the runtime's existing torch/torchvision:

```bash
python -m pip install 'timm==1.0.31' 'tensorboardX==2.6.5' \
  'wandb==0.28.1' 'einops==0.8.2'
```

This is a **starting point, not an independently tested clean installation**.
If imports are missing, consult `requirements.txt` and the saved environment.
Do not upgrade or replace torch/torchvision silently: log the actual versions.

Quick checks (no training):

```bash
python -c 'import torch, torchvision, timm, numpy; print(torch.__version__, torchvision.__version__, timm.__version__); print("cuda:", torch.cuda.is_available())'
python -m py_compile code/main.py code/models/Proposed.py \
  code/models/ProposedAblations.py code/models/matched_resnet.py
python scripts/convnext_protocol_tools/run_experiment.py --help
python scripts/convnext_baseline_tools/run_resnet.py --help
python scripts/convnext_ablation_tools/train_ablation.py --help
python scripts/evaluate_checkpoints.py --help
sha256sum "$ROOT/splits/cifar100_45k_5k_seed2026.npz"
```

The expected split SHA-256 is:
`6035bf41a6a59421c15ea2ce7586b5d469c8387ffde54e4fddd79c686260f467`.
The saved split partitions the **50,000 official CIFAR-100 training images** into
45,000 training and 5,000 validation images. The **10,000 official test images**
are never used for checkpoint selection. CIFAR-100 is fetched by the code as
needed; internet access is required on its first download.

## 2. Training one run (safe first check)

Each runner invokes `code/main.py` in a separate process, with AdamW, 75
epochs, 5-epoch warmup, batch size 64, gradient accumulation 4, LR 0.004,
DropPath 0.1, AMP and EMA enabled. The primary reported model is the **live**
model; validation selects the best checkpoint. The wrappers expect `code/` to
remain inside a Git clone for their provenance commands.

A complete single run can take about 0.3-1.3 GPU-hours depending on model and
runtime. **Do not start this unless you intend to train.**

```bash
python scripts/convnext_protocol_tools/run_experiment.py \
  --repo "$REPO" --root "$ROOT" --data-path "$DATA" \
  --model proposed_tiny --stem 1 --seed 42 \
  --epochs 75 --warmup 5 --batch-size 64 --update-freq 4 \
  --drop-path 0.1 --lr 0.004
```

The runner writes checkpoints and `log.txt` under
`$ROOT/outputs/proposed_tiny_stem1_seed42_75ep/`. The 75-epoch test and
ablation values in `results/tables/` are **historical reference results**, not
guaranteed exact values from a new run on another GPU/runtime.

## 3. Re-run the 30 training configurations

Run these from `reproduction/` after completing section 1. All loops are Bash,
not PowerShell syntax.

### 3.1 Full Proposed Tiny: 2 stems x 3 seeds (6 runs)

```bash
for stem in 1 2; do
  for seed in 42 43 44; do
    python scripts/convnext_protocol_tools/run_experiment.py \
      --repo "$REPO" --root "$ROOT" --data-path "$DATA" \
      --model proposed_tiny --stem "$stem" --seed "$seed" \
      --epochs 75 --warmup 5 --batch-size 64 --update-freq 4 \
      --drop-path 0.1 --lr 0.004
  done
done
```

### 3.2 Parameter-matched ResNet-18: 3 seeds (3 runs)

`code/resnet_match.json` and `code/models/matched_resnet.py` record the
capacity-matched baseline. Parameters are close (not FLOP-matched).

```bash
for seed in 42 43 44; do
  python scripts/convnext_baseline_tools/run_resnet.py \
    --repo "$REPO" --root "$ROOT" --data-path "$DATA" \
    --seed "$seed" --epochs 75 --warmup 5 \
    --batch-size 64 --update-freq 4 --drop-path 0.1 --lr 0.004
done
```

### 3.3 SACA / GRN ablations: 3 variants x 2 stems x 3 seeds (18 runs)

```bash
for variant in no_saca no_grn no_saca_no_grn; do
  for stem in 1 2; do
    for seed in 42 43 44; do
      python scripts/convnext_ablation_tools/train_ablation.py \
        --repo "$REPO" --root "$ROOT" --data-path "$DATA" \
        --variant "$variant" --stem "$stem" --seed "$seed" \
        --epochs 75 --warmup 5 --batch-size 64 --update-freq 4 \
        --drop-path 0.1 --lr 0.004
    done
  done
done
```

### 3.4 Kernel 2x2 / stride 1: 3 seeds (3 runs)

Here `--stem 1` is intentional: the `k2s1` factory implements kernel 2x2,
stride 1, with asymmetric padding.

```bash
for seed in 42 43 44; do
  python scripts/convnext_ablation_tools/train_ablation.py \
    --repo "$REPO" --root "$ROOT" --data-path "$DATA" \
    --variant k2s1 --stem 1 --seed "$seed" \
    --epochs 75 --warmup 5 --batch-size 64 --update-freq 4 \
    --drop-path 0.1 --lr 0.004
done
```

## 4. Regenerating validation tables from saved training logs

The supplied aggregation script reads `log.txt` from **`$ROOT/outputs/`**, not
from the archived `reproduction/logs/` path. After completing the training:

```bash
python scripts/convnext_ablation_tools/summarize_ablations.py \
  --root "$ROOT" --epochs 75
```

It creates `$ROOT/ablation_validation_results.csv` and prints paired stem
differences and the 3-seed mean/sample standard deviation. It covers the eight
full/SACA/GRN variants (24 runs), **not** the kernel/stride control or ResNet.
Historical tables are in `results/tables/`. The code required to regenerate
every figure and derived table from a clean checkout is **not yet fully
validated**; retained tables and original per-seed logs provide the audit trail.

## 5. Independently verify the 9 original best checkpoints

This is **different from retraining**. The script
`scripts/evaluate_checkpoints.py` compares each original checkpoint's live
weights against `final_test_results.csv` and raises an error if the difference
exceeds 0.05 percentage points. It is a **historical consistency check**, not a
general-purpose evaluator of newly trained weights. It was actually executed
on the original artifacts: **9/9 matched**, maximum difference **0.02 pp**.

The original artifacts are held separately from the public Git repository.
Set `ARTIFACT_ROOT` to a directory with:

```text
ARTIFACT_ROOT/
  final_test_results.csv
  splits/cifar100_45k_5k_seed2026.npz
  outputs/
    proposed_tiny_stem1_seed42_75ep/
      checkpoint-best.pth
      log.txt
    proposed_tiny_stem1_seed43_75ep/
      checkpoint-best.pth
      log.txt
    ... (all 9 main runs: both Proposed stems and ResNet, seeds 42-44)
```

`final_test_results.csv` is also tracked as
`results/tables/final_test_results.csv`; if absent from your artifact root,
copy it there. **Weights/checkpoints are not available in the Git repository**;
you must obtain your own trusted originals or retrain. Load checkpoint files
only when they come from a trusted source.

On the machine with the original checkpoints, from `reproduction/`:

```bash
export ARTIFACT_ROOT="/content/drive/MyDrive/convnext_repro"
python scripts/evaluate_checkpoints.py \
  --root "$ARTIFACT_ROOT" --repo "$REPO" \
  --data-path "$DATA" --batch-size 128 \
  --output "$ARTIFACT_ROOT/checkpoint_test_recheck.csv"
```

If using another layout, adjust only `ARTIFACT_ROOT` and retain the directory
names above. A new training run may differ beyond the 0.05 pp verification
threshold even when scientifically legitimate; that does not imply a bad run.
A standalone non-reference-checked test-scoring utility for **newly trained**
checkpoints remains to be packaged and verified.

## 6. Compute time and interpretation

The recorded total for 30 completed trainings is **approximately 28.850
single-GPU hours**. Run-specific timing came from each `console.log`. One
resumed ResNet run (seed 42) required reconstruction: six first-stage epochs
and their validation intervals plus a later 69-epoch timer, giving **0.3381
GPU-h** for that run. These times include training/evaluation as logged but not
installation, failed trials, debugging or all possible overhead. Differences in
GPU type may contribute to wall-clock differences. Do not interpret runtime as
FLOPs. Full-scale Base (300 epochs) was not reproduced.

## 7. Evidence and disclosure

- `configs/runs/`: historical full launch configurations for 30 runs.
- `logs/`: archived per-epoch results; checkpoints themselves are not tracked.
- `metadata/upstream_commit.txt`, `metadata/`: original revision and patches.
- `results/tables/`: raw per-seed scores and derived summaries.
- `DECISIONS.md`: methodology changes and remaining limitations.
- LLM assistance was used for coding, analysis and documentation; the numerical
  results were generated by the recorded experiments, not by an LLM.

## 9. Independent clean-Colab smoke test (completed)

The code was independently smoke-tested in a fresh Google Colab session
from branch `convnext-reproduction-results` at commit
`f637cbb696a41bbd97e80534b6af1e2311d65e80`. The run used
Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130,
`timm==1.0.31`, and NVIDIA Tesla T4. It verified:

- fixed CIFAR-100 validation split SHA-256;
- `main.py --help` and three training runner `--dry-run` commands (4/4 PASS);
- forward pass for all ten experiment architectures (10/10 PASS);
- CIFAR-100 loading, one gradient/AdamW optimization step and validation forward (PASS).

Evidence: [`metadata/clean_smoke_result.json`](metadata/clean_smoke_result.json).
This verifies basic environment compatibility and source portability, not
full model convergence, full reproducibility of 75-epoch runs, or a
from-scratch installation of all historically pinned CUDA wheels.

The recorded per-run GPU cost is about **28.850 GPU-hours** for 30 completed
trainings; the summary was reconstructed from training logs, including
a resumed ResNet seed-42 run. Exact original CSV files are generated
in the Colab working directory and should be kept in `results/tables/`
if published separately.
