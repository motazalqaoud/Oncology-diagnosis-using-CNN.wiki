# Model Architecture

## EfficientNet-B0

The model is an ImageNet-pretrained **EfficientNet-B0** with the classification head replaced by a small `dropout -> linear -> ReLU -> dropout -> linear` stack, fine-tuned end-to-end on HAM10000.

See `src/model.py` for the `SkinLesionClassifier` class.

The trained checkpoint is **16.8 MB** -- small enough to serve from a free-tier Hugging Face Space or load on CPU without special handling. Available from [Hugging Face](https://huggingface.co/motazalqaoud/oncology-skin-lesion-weights) or the [v1.0.0 release](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/releases/tag/v1.0.0).

## Why classification, not segmentation

This is a **classification CNN**, not a U-Net. The task is "which of 7 categories is this lesion" -- a single whole-image decision -- not pixel-by-pixel segmentation. That distinction matters: the U-Net architecture in the sibling [Brain-Tumor-Segmentation](https://github.com/motazalqaoud/Brain-Tumor-Segmentation) repo solves a fundamentally different problem (per-voxel labeling of a 3D volume), and isn't applicable here.

## Why EfficientNet-B0, not a heavier backbone

EfficientNet-B0 was chosen over heavier options (ResNet50, EfficientNet-B4+) as a practical default:

- Trains in a reasonable time on a single consumer GPU
- Small enough to serve cheaply in a Hugging Face Space
- Remains competitive with larger architectures on this particular dataset once fine-tuned

That last point held up in aggregate -- 83.1% accuracy and 0.9647 macro ROC-AUC sit in the same range as published single-backbone transfer-learning results (see [[Evaluation]]). But B0's capacity is a plausible contributor to the weak point: **64.4% malignant sensitivity**, meaning 101 of 284 malignant lesions were missed. Moving to B3/B4 or an ensemble is the most obvious next experiment if that number needs to improve.

## Fine-tuning options

`--freeze_backbone` (in `src/train.py`) freezes the EfficientNet-B0 backbone and only trains the new classification head -- much faster, useful for a quick sanity-check run before committing to a full fine-tune.

## Loss function

Class-weighted cross-entropy, with weights computed by inverse class frequency (see [[Dataset]] for why -- HAM10000 is heavily imbalanced). This is implemented in `compute_class_weights()` in `src/train.py`.

Class weighting improves minority-class recall relative to an unweighted loss, but as the results show, it does not on its own get malignant sensitivity to a clinically useful level.
