# Dataset

## HAM10000

"Human Against Machine with 10000 training images" (Tschandl, Rosendahl & Kittler, 2018) -- 10,015 dermatoscopic images across seven diagnostic categories, each label verified by histopathology, expert consensus, confocal microscopy, or follow-up.

| Class | Meaning | Malignant? |
|---|---|---|
| `akiec` | Actinic keratoses / intraepithelial carcinoma | Pre-malignant |
| `bcc` | Basal cell carcinoma | Malignant |
| `bkl` | Benign keratosis-like lesion | No |
| `df` | Dermatofibroma | No |
| `mel` | Melanoma | Malignant |
| `nv` | Melanocytic nevus (common mole) | No |
| `vasc` | Vascular lesion | No |

## Class imbalance

The dataset is heavily imbalanced: `nv` alone makes up ~67% of all images, while `df` and `vasc` are each under 2%. The training pipeline (`src/train.py`) addresses this with **inverse-frequency class weighting** in the loss function, rather than naive oversampling -- oversampling on a dataset this imbalanced risks overfitting on duplicated minority-class images.

This imbalance is also why the aggregate metrics in [[Evaluation]] look better than the clinically-relevant ones: a model can score a high overall accuracy and AUC while still being unreliable on the minority malignant classes.

## Why lesion-level splitting, not image-level

HAM10000 contains repeat dermatoscopic photographs of the same physical lesion (different angles, lighting, zoom). A naive random train/test split at the image level can put two photos of the *same lesion* on both sides of the split -- the model then partly memorizes that lesion rather than learning to generalize, which silently inflates reported accuracy.

`src/dataset.py`'s `stratified_split` function splits by **lesion ID**, not image ID, so every photo of a given lesion stays entirely within one split (train, val, or test). This is a more honest evaluation, even though it's a stricter one -- and it means the numbers in [[Evaluation]] are not directly comparable to published results that split by image without saying so.

## The actual split used

| Split | Images |
|---|---|
| Train | 7,055 |
| Validation | 1,475 |
| Test | 1,485 |

The test split contains 284 malignant lesions, which is the denominator behind the malignant-sensitivity figure in [[Evaluation]].

## Download

Not bundled in this repo (~2.7GB). Get it from the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) (`HAM10000_metadata.csv` + both image archives), or from Kaggle's HAM10000 mirror if you want to skip the Dataverse download and attach it directly to a Kaggle/Colab notebook.

## Citation

> Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci Data* 5, 180161 (2018). https://doi.org/10.7910/DVN/DBW86T
