"""Train the reproducible PulmoX-Net baseline on a locked manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

# Direct execution from a notebook may set the working directory to
# ``notebooks/`` rather than the repository root.  Put the project root on
# ``sys.path`` before importing the local package in either case.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import ChestXrayDataset, set_seed
from src.pulmoxnet import PulmoXNet


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, object]:
    model.eval()
    losses, labels, predictions, probabilities = [], [], [], []
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            losses.append(criterion(logits, targets).item() * targets.size(0))
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, dim=1).cpu().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="macro", zero_division=0)
    result: dict[str, object] = {
        "loss": sum(losses) / len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }
    try:
        result["macro_auc_ovr"] = roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
    except ValueError:
        result["macro_auc_ovr"] = None
    return result


def file_sha256(path: Path) -> str:
    """Return a stable identifier for an immutable input file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str:
    """Return the checked-out code revision when the script runs in a Git clone."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def log_scalar_metrics(metrics: dict[str, object], prefix: str, step: int | None = None) -> None:
    """Log only numeric scalar values; arrays remain in the JSON report artifact."""
    for name, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            mlflow.log_metric(f"{prefix}{name}", float(value), step=step)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/pulmoxnet_baseline"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--experiment-name", default="pulmoxnet-baseline")
    parser.add_argument("--run-name", default=None, help="Human-readable name shown in MLflow.")
    parser.add_argument(
        "--tracking-uri",
        default="sqlite:///experiments/mlflow.db",
        help="MLflow tracking URI. The local default uses SQLite rather than MLflow's retired file store.",
    )
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = ChestXrayDataset(args.data_dir, args.manifest, "train", training=True, seed=args.seed)
    validation_data = ChestXrayDataset(args.data_dir, args.manifest, "validation", training=False, seed=args.seed)
    test_data = ChestXrayDataset(args.data_dir, args.manifest, "test", training=False, seed=args.seed)
    if train_data.class_names != validation_data.class_names or train_data.class_names != test_data.class_names:
        raise ValueError("Every split must contain the same class labels.")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = PulmoXNet(num_classes=len(train_data.class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=5)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    run_tags = {"code_revision": git_revision(), "manifest_sha256": file_sha256(args.manifest)}
    run_parameters = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": str(device),
        "class_count": len(train_data.class_names),
    }
    with mlflow.start_run(run_name=args.run_name, tags=run_tags):
        mlflow.log_params(run_parameters)
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, total_images = 0.0, 0
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * targets.size(0)
                total_images += targets.size(0)
            validation = evaluate(model, validation_loader, criterion, device)
            validation["epoch"] = epoch
            validation["train_loss"] = total_loss / total_images
            validation["learning_rate"] = optimizer.param_groups[0]["lr"]
            history.append(validation)
            log_scalar_metrics(validation, "validation/", step=epoch)
            scheduler.step(float(validation["loss"]))
            print(f"epoch={epoch:02d} train_loss={validation['train_loss']:.4f} val_loss={validation['loss']:.4f} val_accuracy={validation['accuracy']:.4f}")
            if float(validation["loss"]) < best_loss:
                best_loss = float(validation["loss"])
                torch.save({"model_state": model.state_dict(), "class_names": train_data.class_names, "seed": args.seed}, args.output_dir / "best_model.pt")
        checkpoint = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        test_result = evaluate(model, test_loader, criterion, device)
        report = {
            "device": str(device),
            "class_names": train_data.class_names,
            "paper_target_accuracy": 0.8923,
            "code_revision": git_revision(),
            "manifest_sha256": file_sha256(args.manifest),
            "history": history,
            "held_out_test": test_result,
        }
        report_path = args.output_dir / "metrics.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_scalar_metrics(test_result, "held_out_test/")
        mlflow.log_artifact(str(report_path), "reports")
        mlflow.log_artifact(str(args.manifest), "inputs")
        mlflow.set_tag("output_dir", str(args.output_dir))
    print(f"held_out_test_accuracy={test_result['accuracy']:.4f}; paper_target=0.8923")


if __name__ == "__main__":
    main()
