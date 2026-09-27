# Oncology-diagnosis-using-CNN Wiki

Skin lesion classification on HAM10000 using a fine-tuned EfficientNet-B0. Classifies into 7 diagnostic categories and reports the clinically-actionable metric (malignant-class sensitivity) that plain accuracy hides.

## Pages

- [[Dataset]] -- HAM10000, class breakdown, lesion-level stratified splitting
- [[Model Architecture]] -- EfficientNet-B0 classification head, why not a U-Net
- [[Training Guide]] -- Hardware presets, class-weighted loss, CUDA setup
- [[Evaluation]] -- 7-class metrics, malignant sensitivity/specificity, literature context

## Current status

No checkpoint is bundled in this repo yet -- training requires the 2.7GB HAM10000 dataset (not included) and real compute time. See [[Evaluation]] for the literature benchmarks this model is expected to land near once trained.

## Quick Links

- [README](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN#readme)
- [src/dataset.py](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/blob/main/src/dataset.py) -- lesion-level stratified split, class weighting
- [src/evaluate.py](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/blob/main/src/evaluate.py) -- full clinical metrics
- [Brain-Tumor-Segmentation](https://github.com/motazalqaoud/Brain-Tumor-Segmentation) -- sibling project, 3D tumor segmentation