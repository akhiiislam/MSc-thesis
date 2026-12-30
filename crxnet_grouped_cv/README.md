# CRXNet: leakage-aware evaluation and calibration

Code, duplicate groups and fold lists for the paper *CRXNet: Leakage-Aware Evaluation and Calibration of Chest X-ray
Classification*.

**Authors:** Afroza Islam and Prof. Dr. Rabiul Islam, Rajshahi University of Engineering & Technology (RUET), Bangladesh

This is research code for a public benchmark. It is not a medical device and must not be used for diagnosis.

## Data

**No images are included.** Download them from Kaggle (version 1):
https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1

`data/dhash_groups_and_folds.csv` has one row for each of the 6,743 images:

| Column | Meaning |
|---|---|
| `file` | path inside the Kaggle dataset |
| `label` | class number, 0 to 8 |
| `dhash_group` | near-duplicate group: 256-bit dHash, images linked at Hamming distance 10 or less |
| `reserved_test` | 1 for the 897 reserved images |
| `grouped_fold_seed42`, `43`, `44` | grouped folds 1 to 10; 0 for reserved images |
| `ordinary_fold_seed42` | ordinary stratified folds 1 to 10; 0 for reserved images |

**Use this file instead of creating the folds again.** `StratifiedGroupKFold` gave the published folds with scikit-learn 1.2.2,
1.5.2, 1.6.1 and 1.7.2, but gives different folds from version 1.8.

```python
import pandas as pd
d = pd.read_csv("data/dhash_groups_and_folds.csv")
test = d[d.grouped_fold_seed42 == 1]
train = d[d.grouped_fold_seed42 > 1]      # contains no near-duplicate of a test image at the threshold above
```

`python check_folds.py` checks that no group is split between folds.

## Notebooks

| Notebook | Content |
|---|---|
| `05_updated_crxnet` | CRXNet and ResNet-18: grouped 10-fold CV, calibration, Grad-CAM |
| `06_pulmoxnet_grouped_cv` | PulmoX-Net on the same folds, seed 42 |
| `16_ordinary_vs_grouped_cv` | ordinary against grouped CV, latency and memory |
| `17_pulmoxnet_seeds43_44` | PulmoX-Net, seeds 43 and 44 |
| `18_border_lung_controls` | equal-area occlusion, border-randomized and lung-masked training |

They are written for Kaggle with **GPU T4 x2**: import the notebook, attach the datasets named in its first cell, then choose
*Save & Run All*. Notebooks 05 and 06 create the folds themselves, so they need scikit-learn below 1.8.

## Limits

The groups are a proxy. The dataset has no patient identifiers, so different images of one patient can still be in different folds.

## License

The code is under the MIT License. The images belong to their dataset and keep its license.
