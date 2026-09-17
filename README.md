# Reliable Chest X Ray Classification

This repository implements the first thesis milestone: a reproducible audit and fixed stratified split for the X ray Lung Diseases Images 9 Classes dataset.

## Dataset placement

Download the Kaggle dataset cited in the approved proposal and extract it below this folder:

```text
data/raw/xray_lung_diseases_9classes/
  class_a/
    image_001.png
  class_b/
    image_002.png
```

The immediate child directories are treated as class labels. Do not modify raw data after an audit has been recorded.

## GitHub + Kaggle workflow

This repository is the source of truth for code, dependency declarations, documentation, and the small JSON/CSV metrics or split manifests that you choose to publish. The raw dataset and model checkpoints are deliberately ignored: they are large, may have dataset-license restrictions, and Kaggle already stores them as inputs/outputs.

1. Develop locally, then commit and push the code:

   ```powershell
   git add README.md requirements.txt scripts src .gitignore
   git commit -m "Describe experiment"
   git push origin main
   ```

2. In Kaggle, attach the dataset through the notebook's **Input** panel. Clone this repository in the notebook, install `requirements.txt`, and run the scripts with the mounted input directory and `/kaggle/working` output directory:

   ```python
   !git clone https://github.com/akhiiislam/MSc-thesis.git
   %cd MSc-thesis
   !pip install -r requirements.txt

   DATA_DIR = "/kaggle/input/<your-dataset-slug>"
   !python scripts/audit_and_split.py --data-dir "$DATA_DIR" --output-dir /kaggle/working/dataset_audit
   !python scripts/train_pulmoxnet.py --data-dir "$DATA_DIR" --manifest /kaggle/working/dataset_audit/split_manifest.csv --output-dir /kaggle/working/pulmoxnet-v001 --experiment-name pulmoxnet-baseline --run-name v001 --tracking-uri file:/kaggle/working/mlruns --num-workers 2
   ```

3. Save the Kaggle version so its inputs and generated files are recorded. MLflow records hyperparameters, epoch-level validation metrics, final test metrics, the code revision, and a SHA-256 of the split manifest under `/kaggle/working/mlruns`. Download only the small, publication-worthy outputs (for example `metrics.json`, `audit.json`, and `split_manifest.csv`) into `experiments/` and add them intentionally to GitHub. Do not add `kaggle.json`, raw images, MLflow's local backend, or checkpoint files.

Before a serious run, pin the exact code revision in the notebook with `!git checkout <commit-sha>`. That makes each Kaggle result traceable to a GitHub commit.

## Run the audit and create the split

Use Python 3.10+ and Pillow:

```powershell
python -m pip install -r requirements.txt
python scripts/audit_and_split.py --data-dir data/raw/xray_lung_diseases_9classes
```

The command writes versioned outputs under `artifacts/dataset_audit/`:

- `audit.json`: image counts, class balance, sizes, invalid files, and duplicate groups.
- `inventory.csv`: one row per source image, including SHA-256.
- `split_manifest.csv`: the immutable train/validation/test assignment.
- `split_summary.json`: split counts and the seed/ratios used.

By default, the split is 70% train, 15% validation, and 15% test, stratified independently within each class with seed `20260905`. Exact duplicate images with the same label are assigned together to a single split, preventing leakage without altering the raw data. Images with conflicting labels but identical content are recorded and excluded from the training manifest; invalid images are likewise recorded and excluded, never deleted.

After reviewing the audit, commit the manifest before any model training. All later model scripts must consume `split_manifest.csv`; they must not resplit the images.

## PulmoX Net baseline reproduction

The baseline faithfully encodes the published protocol: median 3x3, Gaussian 3x3 (sigma 1.0), CLAHE (clip 2.0, tiles 8x8), 299x299, [0,1] normalization, training-only augmentation, Xception followed by SE attention, Adam 0.001, weight decay 1e-4, dropout 0.5, batch 32, 25 epochs, and ReduceLROnPlateau (factor 0.1, patience 5).

For the closest published split proportions, create a separate immutable manifest with the paper's reported 70.65%/9.37%/19.98% train/validation/test proportions. Preserve the original 70/15/15 manifest rather than overwriting it.

```powershell
python scripts/audit_and_split.py `
  --data-dir data/raw/xray_lung_diseases_9classes `
  --output-dir artifacts/pulmoxnet_paper_split `
  --train-ratio 0.7065 --validation-ratio 0.0937 --test-ratio 0.1998
```

```powershell
python scripts/train_pulmoxnet.py `
  --data-dir data/raw/xray_lung_diseases_9classes `
  --manifest artifacts/pulmoxnet_paper_split/split_manifest.csv
```

The result is written to `artifacts/pulmoxnet_baseline/metrics.json`, with the best validation-loss checkpoint in `best_model.pt`. The paper reports 89.23% held-out test accuracy. Its exact split seed and source code are not published, so this repository can reproduce the stated method and compare the result to 89.23%, but cannot honestly guarantee an identical result.
