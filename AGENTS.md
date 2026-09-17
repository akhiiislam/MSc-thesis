# Project operating instructions

## Dataset

The project dataset is **X-Ray Lung Diseases Images (9 Classes)**, Kaggle dataset version 1:

https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1

Whenever discussing, documenting, or citing the data, use this URL as the canonical dataset reference.

## Training and experiment tracking

- Run all model training in Kaggle notebooks, using the Kaggle-mounted input dataset rather than copying, altering, or deleting it.
- Track experiments locally in this workspace with MLflow. Store only run metadata, metrics, parameters, model outputs, and other generated artifacts locally; do not store, sync, or duplicate the Kaggle dataset locally unless the user explicitly requests it.
- If a Kaggle notebook cannot directly reach the local MLflow tracking server, use a safe alternative: export/download only the generated MLflow run artifacts and ingest or log them locally. Do not solve connectivity, storage, quota, or notebook issues by removing or changing the dataset.

## Dataset safety (mandatory)

- Never delete, move, rename, overwrite, modify, unmount, or recursively clean the Kaggle dataset or its input directory.
- Never run destructive commands against a dataset path, including `rm`, `rmdir`, `Remove-Item`, cleanup scripts, or wildcard deletes.
- Treat Kaggle input directories as read-only. Write temporary files, caches, checkpoints, and predictions only to a separate working/output directory.
- When running or repairing a notebook through MCP or any other automation, preserve the dataset intact. If an operation fails because of data paths, disk space, permissions, or connectivity, diagnose and use non-destructive workarounds first.
