# Evaluation

## Why not just accuracy

A model that's 95% accurate overall but misses melanomas is not a usable screening aid. This repo's `src/evaluate.py` reports the clinically-actionable numbers alongside overall accuracy, rather than stopping at accuracy the way most public tutorials do.

## Running evaluation

```bash
python src/evaluate.py --data_dir HAM10000 --checkpoint checkpoints/best_model.pth
```

## Results

Measured on the held-out test split (1,485 images, lesion-level stratified -- see [[Dataset]]):

| Metric | Value |
|---|---|
| **7-class accuracy** | **83.1%** |
| **Macro ROC-AUC** (one-vs-rest) | **0.9647** |
| **Malignant sensitivity** | **64.4%** |
| **Malignant specificity** | **94.1%** |
| Binary ROC-AUC (malignant vs benign) | 0.920 |
| False negatives (missed malignant) | **101 of 284** |

Binary malignant-vs-benign confusion matrix:

| | Predicted malignant | Predicted benign |
|---|---|---|
| **Actually malignant** | TP = 183 | **FN = 101** |
| **Actually benign** | FP = 71 | TN = 1130 |

## What these numbers actually mean

The macro ROC-AUC of 0.9647 looks excellent, and the 83.1% accuracy looks respectable. Neither is the number that matters.

**The model misses 36% of malignant lesions.** 101 of 284 malignant cases in the test set were classified as benign. In a screening context a false negative is the expensive error -- it sends someone home with an untreated melanoma -- and a 64.4% sensitivity is far below what any deployable screening aid would require.

The high specificity (94.1%) and high AUC are partly an artifact of the class imbalance: `nv` alone is ~67% of HAM10000 (see [[Dataset]]), so a model can score well on aggregate metrics while still being unreliable on the minority malignant classes that matter clinically.

Paths to improve sensitivity, roughly in order of effort:

1. **Lower the decision threshold** for the malignant classes -- trades specificity for sensitivity, and needs no retraining
2. **A heavier backbone** (EfficientNet-B3/B4, ResNet50) -- see [[Model Architecture]] for why B0 was the starting point
3. **Heavier augmentation** targeted at the minority malignant classes
4. **Ensembling** across several fine-tuned backbones

## Literature context

Published results on HAM10000 using comparable transfer-learning CNNs, for reference:

| Approach (literature) | Accuracy | Notes |
|---|---|---|
| Inception-V3 transfer learning | ~85% | Alam et al. |
| ResNet50 transfer learning | ~82% | Akter et al. |
| MobileNetV2 fine-tuned | ~95.1% | 7-class, AUC 0.94 |
| Multimodal (image + patient metadata) | ~94.1% | AUC 0.943 |

This model's 83.1% sits in the same range as the single-backbone transfer-learning results, and below the multimodal and heavily-tuned ones. Worth noting: most published HAM10000 numbers do **not** state whether they split by lesion or by image. Image-level splitting leaks duplicate photographs of the same lesion across train and test and inflates accuracy, so these figures are not strictly comparable to this repo's lesion-level result -- see [[Dataset]].

## Trained weights

`best_model.pth` (16.8 MB) is available from [Hugging Face](https://huggingface.co/motazalqaoud/oncology-skin-lesion-weights) or the [v1.0.0 release](https://github.com/motazalqaoud/Oncology-diagnosis-using-CNN/releases/tag/v1.0.0).

## Limitations

**This is a research and portfolio project, not a medical device.** Not validated prospectively, not reviewed by a regulatory body, and must never be used to make or defer an actual diagnosis. HAM10000 also skews toward lighter Fitzpatrick skin types, a well-documented limitation of most public dermatology datasets.

## References

- Tschandl, P., Rosendahl, C. & Kittler, H. (2018). The HAM10000 dataset. *Scientific Data*, 5, 180161.
- Alam, T.M. et al. Skin lesion classification with Inception-V3 on HAM10000.
- Akter, M. et al. Skin lesion classification with ResNet50 on HAM10000.
- Multimodal (ALBEF) skin lesion classification on HAM10000, medRxiv 2024.
