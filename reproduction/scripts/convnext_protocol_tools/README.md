# Controlled CIFAR-100 experiments for Proposed ConvNeXt

The original code is https://github.com/southerly7/Proposed. This package does not contain the author's code.

## First Colab runtime

```python
from google.colab import drive
from pathlib import Path
import subprocess

drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/convnext_repro')
TOOLS = ROOT/'tools'
%pip install -q 'timm==1.0.32' tensorboardX wandb
import wandb
wandb.login()
```

Upload/unzip these tools to `ROOT/tools`.

```python
!git clone https://github.com/southerly7/Proposed.git /content/Proposed_exp
!python {TOOLS}/prepare_protocol.py --repo /content/Proposed_exp
!python {TOOLS}/make_split.py --data-path /content/cifar_data --out {ROOT}/splits/cifar100_45k_5k_seed2026.npz
!python {TOOLS}/run_experiment.py --repo /content/Proposed_exp --stem 1 --seed 42 --epochs 75 --dry-run
```

NOTE: The four command lines above are notebook commands, not a standalone `.py` file; run them as separate Colab cells after setting `ROOT` and `TOOLS`.

## Training

```python
!python {TOOLS}/run_experiment.py --repo /content/Proposed_exp --model proposed_tiny --stem 1 --seed 42 --epochs 75
```

Run the exact same command with `--stem 2` in another independent GPU runtime (after cloning and running prepare_protocol there), and then with seed 43 and 44. All runs use the same split NPZ on Google Drive.

## Notes

- `--stem_patch_size` affects the *model*, not the input data resolution; all images are 32×32.
- Validation is a fixed 5,000-image stratified subset of original CIFAR-100 TRAIN; TEST is not used during training.
- Results (checkpoint, JSONL validation metrics, git diff, packages) persist in the run's Drive output folder.
- W&B run identity is deterministic; re-running the same job resumes W&B and the author's numeric checkpoint automatically.
- `torch.load(..., weights_only=False)` is intended *only for your own trusted checkpoints*.
- The first smoke run and resume must be verified before scheduling nine jobs.
- ResNet is not implemented in this package; it will require a separate matched-parameter baseline.
