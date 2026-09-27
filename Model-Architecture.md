# Model Architecture

## EfficientNet-B0

The model is an ImageNet-pretrained **EfficientNet-B0** with the classification head replaced by a small `dropout -> linear -> ReLU -> dropout -> linear` stack, fine-tuned end-to-end on HAM10000.

See `src/model.py` for the `SkinLesionClassifier` class.

## Why classification, not segmentation

This is a **classification CNN**, not a U-Net. The task is "which of 7 categories is this lesion" -- a single whole-image decision -- not pixel-by-pixel segmentation. That distinction matters: the U-Net architecture in the sibling [Brain-Tumor-Segmentation](https://github.com/motazalqaoud/Brain-Tumor-Segmentation) repo solves a fundamentally different problem (per-voxel labeling of a 3D volume), and isn't applicable here.

## Why EfficientNet-B0, not a heavier backbone

EfficientNet-B0 was chosen over heavier options (ResNet50, EfficientNet-B4+) as a practical default:

- Trains in a reasonable time on a single consumer GPU
- Small enough to serve cheaply in a Hugging Face Space
- Remains competitive with larger architectures on this particular dataset once fine-tuned (see [[Evaluation]] for literature comparisons)

## Fine-tuning options

`--freeze_backbone` (in `src/train.py`) freezes the EfficientNet-B0 backbone and only trains the new classification head -- much faster, useful for a quick sanity-check run before committing to a full fine-tune.

## Loss function

Class-weighted cross-entropy, with weights computed by inverse class frequency (see [[Dataset]] for why -- HAM10000 is heavily imbalanced). This is implemented in `compute_class_weights()` in `src/train.py`.