# Reproducing the Experiments

This repository documents 30 CIFAR-100 training runs:
10 configurations, each evaluated with seeds 42, 43 and 44.

All training experiments use:
- 75 epochs
- 5 warmup epochs
- Batch size 64
- Gradient accumulation factor 4
- Learning rate 0.004
- Drop path rate 0.1

Historical configurations are stored in `configs/runs/`.

## 1. Environment and Paths

Run these commands from the repository root.

```bash
export REPO="$PWD/code"
export ROOT="$PWD/run_artifacts"
export DATA="/content/cifar_data"

mkdir -p "$ROOT/splits"
cp splits/cifar100_45k_5k_seed2026.npz "$ROOT/splits/"
```

Dependencies are recorded in `requirements.txt`.
The complete original environment is in
`metadata/environment.txt`.

CUDA-specific PyTorch wheels may require a compatible index.

IMPORTANT: These commands are reconstructed from saved
configurations. They still require a clean-environment
smoke test before being considered independently verified.

## 2. Proposed Tiny — Original Stem Configurations

Six runs: 2 stems x 3 seeds.

```bash
for stem in 1 2; do
  for seed in 42 43 44; do
    python scripts/convnext_protocol_tools/run_experiment.py \
      --repo "$REPO" \
      --root "$ROOT" \
      --data-path "$DATA" \
      --model proposed_tiny \
      --stem "$stem" \
      --seed "$seed" \
      --epochs 75 \
      --warmup 5 \
      --batch-size 64 \
      --update-freq 4 \
      --drop-path 0.1 \
      --lr 0.004
  done
done
```

## 3. Parameter-Matched ResNet-18

Three runs.

```bash
for seed in 42 43 44; do
  python scripts/convnext_baseline_tools/run_resnet.py \
    --repo "$REPO" \
    --root "$ROOT" \
    --data-path "$DATA" \
    --seed "$seed" \
    --epochs 75 \
    --warmup 5 \
    --batch-size 64 \
    --update-freq 4 \
    --drop-path 0.1 \
    --lr 0.004
done
```

## 4. SACA and GRN Ablations

Eighteen runs: 3 variants x 2 stems x 3 seeds.

```bash
for variant in no_saca no_grn no_saca_no_grn; do
  for stem in 1 2; do
    for seed in 42 43 44; do
      python scripts/convnext_ablation_tools/train_ablation.py \
        --repo "$REPO" \
        --root "$ROOT" \
        --data-path "$DATA" \
        --variant "$variant" \
        --stem "$stem" \
        --seed "$seed" \
        --epochs 75 \
        --warmup 5 \
        --batch-size 64 \
        --update-freq 4 \
        --drop-path 0.1 \
        --lr 0.004
    done
  done
done
```

## 5. Kernel Size vs. Stride

Three runs: kernel 2x2, stride 1.

```bash
for seed in 42 43 44; do
  python scripts/convnext_ablation_tools/train_ablation.py \
    --repo "$REPO" \
    --root "$ROOT" \
    --data-path "$DATA" \
    --variant k2s1 \
    --stem 1 \
    --seed "$seed" \
    --epochs 75 \
    --warmup 5 \
    --batch-size 64 \
    --update-freq 4 \
    --drop-path 0.1 \
    --lr 0.004
done
```

## 6. Aggregate Ablation Results

```bash
python scripts/convnext_ablation_tools/summarize_ablations.py \
  --root "$ROOT" \
  --epochs 75
```

Original results are provided in `results/tables/`.

Test evaluation and plot reproduction will be documented
after verifying the corresponding scripts.

## 7. Reproducibility Notes

- Upstream commit:
  0c57846d62c25ac548d7810d425f00b9299a8e54
- Fixed CIFAR-100 split: `splits/`.
- Historical run configurations: `configs/runs/`.
- Training logs: `logs/`.
- Full-scale Base training was not reproduced.
- Checkpoints are retained separately from Git.

## 8. Checkpoint-Based Test Evaluation

The nine main checkpoints were independently re-evaluated
on CIFAR-100 test. All nine matched the recorded metrics
within 0.02 percentage points.

The checkpoint files are stored separately from Git.

After placing the checkpoints in the original `outputs/`
directory structure, run:

    python scripts/evaluate_checkpoints.py \
      --root /path/to/convnext_repro \
      --repo code \
      --data-path /path/to/cifar_data \
      --batch-size 128

The results are in:
`results/tables/checkpoint_test_recheck.csv`.

The root directory must contain the saved checkpoints,
the original reference CSV, and the fixed split.
