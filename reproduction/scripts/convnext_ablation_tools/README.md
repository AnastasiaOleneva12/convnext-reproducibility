# ConvNeXt CIFAR-100: controlled component ablations

Independent source supplement to `southerly7/Proposed`, designed for the already-created
`convnext_protocol_tools/prepare_protocol.py` 45k/5k split and 75-epoch protocol.
The original `models/Proposed.py`, `proposed_tiny` factory, and pre-existing checkpoints remain untouched.

## Research questions / conditions

* **Full** Proposed Tiny with stem 1×1/stride1 and stem 2×2/stride2: **already trained**, 3 seeds each.
* **Remove both SACA and GRN**, with both stems: **first stage to run** (6 new runs).
* **Remove SACA only** or **GRN only**, with both stems: second stage (12 new runs).
* **2×2 kernel, stride1**, full model, original 32×32 feature size: optional controlled size-versus-stride test (3 runs). Implemented via a third factory. Note the symmetric `same` padding for the even kernel.

The SACA module is removed **only** from the two attention transitions (`mixSACA` replaced with Identity), leaving each corresponding LayerNorm intact. The GRN layer inside each of the 15 blocks is replaced with Identity. These are actual architectural deletions, not freezing. Counts of trainable parameters therefore differ; record the parameter counts with results. Both interventions preserve every other module.

All new models are instantiated and initialized as the complete original model *before* removal, so the unchanged weights receive the same seeded initialization. `proposed_tiny_k2s1` replaces the initial convolution after that initialization with a 2×2/stride1 convolution, `padding='same'` and original truncated-normal weight initialization. It keeps the input feature map 32×32, unlike original 2×2/stride2 (16×16).

**No test-set use** until the fixed protocol and analysis have been frozen. Compare `best_val_top1` on 5k validation, then evaluate saved validation-selected checkpoints once on the standard 10k test set.

## Installation inside Google Colab

1. Mount Drive. Expect `/content/drive/MyDrive/convnext_repro` with previous experiment outputs and `splits/cifar100_45k_5k_seed2026.npz`.
2. Unzip `convnext_ablation_tools.zip` **inside** the root directory (a `convnext_ablation_tools/` folder is created).
3. Restore the previous compatible repo `/content/Proposed_exp`. If it is absent, clone upstream and run `convnext_protocol_tools/prepare_protocol.py --repo /content/Proposed_exp` (as in previous notebooks).
4. Install `timm==1.0.32`, `wandb`, `tensorboardX` as needed; do not use `wandb.login()`.
5. Run:

```bash
python -u /content/drive/MyDrive/convnext_repro/convnext_ablation_tools/prepare_ablations.py --repo /content/Proposed_exp
python -u /content/drive/MyDrive/convnext_repro/convnext_ablation_tools/smoke_ablations.py --repo /content/Proposed_exp
```

## Two-epoch smoke test for first condition

```bash
python -u /content/drive/MyDrive/convnext_repro/convnext_ablation_tools/train_ablation.py \
  --repo /content/Proposed_exp --root /content/drive/MyDrive/convnext_repro \
  --variant no_saca_no_grn --stem 1 --seed 42 --epochs 2 --warmup 1
```

The smoke test has its own `*_2ep` directory. It is *not* resumed into the 75-epoch schedule.

## Main training

```bash
python -u /content/drive/MyDrive/convnext_repro/convnext_ablation_tools/train_ablation.py \
  --repo /content/Proposed_exp --root /content/drive/MyDrive/convnext_repro \
  --variant no_saca_no_grn --stem 1 --seed 42 --epochs 75 --warmup 5
```

Repeat `--seed 43`, `--seed 44`, and `--stem 2`. Keep same optimizer, AMP, EMA, batch size 64,
accumulation 4, LR 0.004, WD 0.05, DropPath 0.1, fixed split, augmentation, best-on-val checkpoint, and original training script. Main ablations log to `outputs/proposed_tiny_no_saca_no_grn_stem{1,2}_seed{42,43,44}_75ep/`.

W&B is **forced to offline** during training and writes into `MyDrive/convnext_repro/wandb_offline`. Training and checkpoints remain under `outputs`; no CoreWeave login needed. If runtime disconnects, rerun the **exact** command to resume according to the earlier patched `utils.py` and `main.py`. The standalone training command emits live progress in Colab (use `!python -u`, not subprocess.run). `console.log` is buffered locally and copied to Drive on normal exit or interrupt; on abrupt runtime loss the original epochwise `log.txt` and checkpoints are the source of truth. Snapshots of new code and experiment configs are copied into each run folder.

## Remaining conditions

Use `--variant no_saca` and `--variant no_grn` (both `--stem 1` and `--stem 2`). For the controlled same-resolution stem experiment use `--variant k2s1 --stem 1`. The baseline full 1×1 is available without retraining.

## Validation summaries

```bash
python /content/drive/MyDrive/convnext_repro/convnext_ablation_tools/summarize_ablations.py --root /content/drive/MyDrive/convnext_repro
```

This includes completed original `proposed_tiny_stem{1,2}_seed{42,43,44}_75ep` runs. Repeated seeds are paired, and raw per-seed validation results go to `ablation_validation_results.csv`.

## Fairness / limits

* Removing SACA/GRN also reduces parameter count; this is a standard ablation but not strictly equal-parameter. The primary ResNet comparison is matched to 0.13% relative error.
* Stem 1×1/stride1 versus 2×2/stride2 changes kernel size **and** spatial resolution; 2×2/stride1 isolates kernel size while holding output resolution fixed, but changes padding geometry.
* Shared hyperparameters are held fixed; this does not guarantee equal optimization of different architectures.
* Stochastic GPU nondeterminism can remain; show mean and standard deviation for 3 seeds.
* EMA remains enabled to match the old run but primary scores should use live model (earlier EMA/BatchNorm problem persists).
* For the decision journal: record introduction of these component ablations and the optional kernel/stride control as *post-registration* work if not in the original preregistration.
