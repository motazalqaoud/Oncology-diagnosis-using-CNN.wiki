# Training Guide

## Basic usage

```bash
python src/train.py --data_dir HAM10000 --config configs/gpu_8gb.json
```

Or set everything manually, without a preset:

```bash
python src/train.py --data_dir HAM10000 --epochs 30 --batch_size 32
```

Any explicit CLI flag overrides the config file's value, so `--config configs/cpu.json --epochs 5` runs the CPU preset's batch size with a shorter run.

## Hardware presets

| Config | Hardware | Batch size | AMP |
|---|---|---|---|
| `configs/cpu.json` | No GPU (pipeline verification only) | 8 | Off |
| `configs/gpu_8gb.json` | RTX 3060 / 4060 | 32 | On |
| `configs/gpu_16gb_plus.json` | V100 / A100 (HPC) | 128 | On |

## What happens during training

- **Class-weighted cross-entropy loss** -- see [[Model Architecture]] and [[Dataset]] for why
- **Mixed precision (AMP)** when enabled in the config -- faster, lower memory
- **`ReduceLROnPlateau`** learning-rate scheduling
- **Early stopping** on validation loss (default patience: 6 epochs)
- Best checkpoint saved to `checkpoints/best_model.pth`, plus a `training_log.csv` of per-epoch metrics

Add `--freeze_backbone` for a fast sanity-check run that only trains the classification head (see [[Model Architecture]]).

## CUDA setup

If training on an HPC cluster (SLURM) or your own NVIDIA GPU:

**1. Install NVIDIA drivers** (skip on a shared HPC -- already provided)
```bash
nvidia-smi  # verify: should show your GPU name and driver version
```

**2. Install PyTorch with CUDA**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**3. Verify CUDA is visible to PyTorch**
```python
import torch
print(torch.cuda.is_available())      # True
print(torch.cuda.get_device_name(0))  # Your GPU name
```

**On a SLURM cluster**, request a GPU node and load the relevant modules first:
```bash
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
module load cuda anaconda3
```
(exact module names vary by cluster -- check `module avail`)

If CUDA isn't available, `train.py` automatically falls back to CPU -- slower but functional. Use `configs/cpu.json` in that case.

## Fastest path to real numbers

HAM10000 (2.7GB) is far smaller than the 12K Kaggle brain tumor set trained in [Brain-Tumor-Segmentation](https://github.com/motazalqaoud/Brain-Tumor-Segmentation) -- this trains in well under an hour on any free-tier GPU notebook (Kaggle, Colab), no HPC queue required. Kaggle also hosts a direct HAM10000 mirror you can attach to a notebook without the Harvard Dataverse download.