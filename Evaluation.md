# Evaluation

## Why not just accuracy

A model that's 95% accurate overall but misses melanomas is not a usable screening aid. This repo's `src/evaluate.py` reports the clinically-actionable numbers alongside overall accuracy, rather than stopping at accuracy the way most public tutorials do.

## Running evaluation

```bash
python src/evaluate.py --data_dir HAM10000 --checkpoint checkpoints/best_model.pth
```

## What it reports

On the held-out test split (from the lesion-level stratified split -- see [[Dataset]]):

- Full 7-class precision / recall / F1 and confusion matrix
- Macro-average ROC-AUC (one-vs-rest)
- **Binary malignant-vs-benign sensitivity, specificity, and AUC** -- the clinically actionable numbers
- The raw **false-negative count** (missed malignant lesions) -- the single most important number to scrutinize before considering any downstream use

## Current status

No checkpoint is bundled in this repo yet -- training requires the 2.7GB HAM10000 dataset (not included) and real compute time. See [[Training Guide]] for the fastest path to a real checkpoint.

## Literature context

For context on what a correctly-trained model of this type should achieve, published results on this exact dataset using comparable transfer-learning CNNs report:

| Approach (literature) | Accuracy | Notes |
|---|---|---|
| Inception-V3 transfer learning | ~85% | Alam et al. |
| ResNet50 transfer learning | ~82% | Akter et al. |
| MobileNetV2 fine-tuned | ~95.1% | 7-class, AUC 0.94 |
| Multimodal (image + patient metadata) | ~94.1% | AUC 0.943 |

These are reported numbers from published work on HAM10000, included to set a realistic expectation range -- **not** results from this specific checkpoint, since none has been trained yet.

## References

- Tschandl, P., Rosendahl, C. & Kittler, H. (2018). The HAM10000 dataset. *Scientific Data*, 5, 180161.
- Alam, T.M. et al. Skin lesion classification with Inception-V3 on HAM10000.
- Akter, M. et al. Skin lesion classification with ResNet50 on HAM10000.
- Multimodal (ALBEF) skin lesion classification on HAM10000, medRxiv 2024.