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

## The published run

The checkpoint distributed with this project was trained for **20 epochs**, with the best validation loss reached at **epoch 14** (training continued to 20; the epoch-14 weights were kept). It produced 83.1% test accuracy and 64.4% malignant sensitivity -- full numbers in [[Evaluation]].

The resulting `best_model.pth` is 16.8 MB and is published on [Hugging Face](https://huggingface.co/motazalqaoud/oncology-skin-lesion-weights) and attached to the [v1.0.0 release](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/releases/tag/v1.0.0), so you can evaluate or fine-tune from it without retraining from scratch.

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

## Reproducing or improving on the result

HAM10000 (2.7GB) is small enough to train in well under an hour on any free-tier GPU notebook (Kaggle, Colab) -- no HPC queue required. Kaggle also hosts a direct HAM10000 mirror you can attach to a notebook without the Harvard Dataverse download.

If you're trying to beat the published numbers, the weak point is malignant sensitivity, not accuracy. See the improvement paths listed in [[Evaluation]] -- threshold tuning costs nothing and is the first thing to try.
