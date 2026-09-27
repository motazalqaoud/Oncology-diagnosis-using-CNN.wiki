# Oncology-diagnosis-using-CNN Wiki

Skin lesion classification on HAM10000 using a fine-tuned EfficientNet-B0. Classifies into 7 diagnostic categories and reports the clinically-actionable metric (malignant-class sensitivity) that plain accuracy hides.

## Pages

- [[Dataset]] -- HAM10000, class breakdown, lesion-level stratified splitting
- [[Model Architecture]] -- EfficientNet-B0 classification head, why not a U-Net
- [[Training Guide]] -- Hardware presets, class-weighted loss, CUDA setup
- [[Evaluation]] -- 7-class metrics, malignant sensitivity/specificity, literature context

## Current status

**Trained.** The model has been fine-tuned on the full HAM10000 set and evaluated on a held-out, lesion-level test split of 1,485 images:

| Metric | Value |
|---|---|
| 7-class accuracy | **83.1%** |
| Macro ROC-AUC | **0.9647** |
| Malignant-class sensitivity | **64.4%** |
| Malignant-class specificity | **94.1%** |
| Missed malignant lesions | **101 of 284** |

The headline accuracy is the least interesting number here. The one to scrutinize is the 101 missed malignant lesions -- see [[Evaluation]] for why that rules this out as a screening aid in its current form.

## Trained weights

The checkpoint (`best_model.pth`, 16.8 MB) is published in two places:

- **Hugging Face Hub:** [motazalqaoud/oncology-skin-lesion-weights](https://huggingface.co/motazalqaoud/oncology-skin-lesion-weights)
- **GitHub Release:** attached to [v1.0.0](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/releases/tag/v1.0.0)

## Quick Links

- [README](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN#readme)
- [src/dataset.py](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/blob/main/src/dataset.py) -- lesion-level stratified split, class weighting
- [src/evaluate.py](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/blob/main/src/evaluate.py) -- full clinical metrics
- [Brain-Tumor-Segmentation](https://github.com/motazalqaoud/Brain-Tumor-Segmentation) -- sibling project, 3D tumor segmentation
