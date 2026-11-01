"""Log a downloaded Kaggle Updated_CRXNet run (mlflow_ingest.json + artifacts) to local MLflow."""
import json
import sys
from pathlib import Path

import mlflow

src = Path(sys.argv[1])
meta = json.loads((src / "mlflow_ingest.json").read_text())
mlflow.set_tracking_uri("sqlite:///experiments/mlflow.db")
mlflow.set_experiment(meta["experiment"])
with mlflow.start_run(run_name="kaggle_updated-crxnet_v7_rev2"):
    mlflow.log_params({k: str(v) for k, v in meta["params"].items()})
    mlflow.set_tags({"kaggle_notebook": "akhiislam/updated-crxnet", "kaggle_version": "7",
                     "accelerator": "GPU T4 x2", "runtime_s": "29234",
                     "dataset": "https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1"})
    mlflow.log_metrics({k: float(v) for k, v in meta["metrics"].items()})
    for f in src.rglob("*"):
        if f.is_file():
            rel = f.parent.relative_to(src)
            mlflow.log_artifact(str(f), artifact_path=str(rel) if str(rel) != "." else None)
print("logged", len(meta["metrics"]), "metrics")
