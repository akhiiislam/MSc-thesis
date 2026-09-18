# Reliable Chest X Ray Classification

This repository implements the first thesis milestone: a reproducible audit and fixed stratified split for the X ray Lung Diseases Images 9 Classes dataset.

## Dataset placement

Download the dataset cited in the approved proposal and extract it below this folder:

```text
Data_Set/
  class_a/
    image_001.png
  class_b/
    image_002.png
```

The immediate child directories are treated as class labels. Do not modify raw data after an audit has been recorded.

## Local UV workflow

This repository is the source of truth for code, dependency declarations, documentation, and the small JSON/CSV metrics or split manifests that you choose to publish. The raw dataset, model checkpoints, MLflow database, and Python environment are deliberately ignored.

1. Install the locked local training and notebook environment:

   ```powershell
   uv sync
   ```

2. Run the local paper-protocol notebook:

   ```powershell
   uv run jupyter lab notebooks/03_pulmoxnet_paper_reproduction.ipynb
   ```

   The notebook defaults to `Data_Set`. To use another existing read-only directory, set the `PULMOXNET_DATA_DIR` environment variable before starting Jupyter.

3. MLflow records hyperparameters, epoch-level validation metrics, final held-out test metrics, the code revision, and a SHA-256 of the split manifest in `experiments/mlflow.db` (with local artifacts). Commit only intentional small experiment reports and manifests; never commit the raw images, checkpoints, or MLflow database.

## Run the audit and create the split

Use Python 3.10+ and Pillow:

```powershell
uv run python scripts/audit_and_split.py --data-dir Data_Set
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
uv run python scripts/audit_and_split.py `
  --data-dir Data_Set `
  --output-dir artifacts/pulmoxnet_paper_split `
  --train-ratio 0.7065 --validation-ratio 0.0937 --test-ratio 0.1998
```

```powershell
uv run python scripts/train_pulmoxnet.py `
  --data-dir Data_Set `
  --manifest artifacts/pulmoxnet_paper_split/split_manifest.csv
```

The result is written to `artifacts/pulmoxnet_baseline/metrics.json`, with the best validation-loss checkpoint in `best_model.pt`. The paper reports 89.23% held-out test accuracy. Its exact split seed and source code are not published, so this repository can reproduce the stated method and compare the result to 89.23%, but cannot honestly guarantee an identical result.
