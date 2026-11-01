"""Paired comparison of models trained on the identical duplicate-grouped folds (seed 42).

Reads per-fold npz files (cv_idx, cv_logits, test_idx, test_logits) for CRXNet, ResNet-18 and, when present,
PulmoX-Net; reports OOF accuracy / macro P, R, F1 / AUROC, exact McNemar tests against CRXNet, and the mean
single-model accuracy on the untouched grouped test fold. Class labels are rebuilt from the dataset folder order.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

root = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/crxnet_cross_validation/cv_v7/folds")
labels = np.load(sys.argv[2]) if len(sys.argv) > 2 else None


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def load(prefix):
    files = sorted(root.glob(f"{prefix}_s42_f*.npz"))
    if len(files) != 10:
        return None
    idx, P, test_acc = [], [], []
    for f in files:
        d = np.load(f)
        idx.append(d["cv_idx"]); P.append(softmax(d["cv_logits"]))
        test_acc.append((d["test_idx"], d["test_logits"].argmax(1)))
    idx = np.concatenate(idx); P = np.concatenate(P)
    order = np.argsort(idx)
    return idx[order], P[order], test_acc


models = {name: load(prefix) for name, prefix in
          [("CRXNet", "crx_ls05"), ("ResNet-18", "resnet18"), ("PulmoX-Net", "pulmox")]}
models = {k: v for k, v in models.items() if v is not None}
y = labels if labels is not None else None
out = {}
base_idx, base_P, _ = models["CRXNet"]
for name, (idx, P, test) in models.items():
    assert np.array_equal(idx, base_idx), f"{name} OOF indices differ from CRXNet: folds are not identical"
for name, (idx, P, test) in models.items():
    if y is None:
        raise SystemExit("pass the label array (y_all.npy) as the second argument")
    yy = y[idx]
    pred = P.argmax(1)
    row = dict(accuracy=accuracy_score(yy, pred), macro_precision=precision_score(yy, pred, average="macro"),
               macro_recall=recall_score(yy, pred, average="macro"), macro_f1=f1_score(yy, pred, average="macro"),
               macro_auc=roc_auc_score(yy, P, multi_class="ovr", average="macro"),
               test_fold_acc_mean=float(np.mean([(y[ti] == tp).mean() for ti, tp in test])),
               test_fold_acc_sd=float(np.std([(y[ti] == tp).mean() for ti, tp in test], ddof=1)))
    if name != "CRXNet":
        a = base_P.argmax(1) == yy
        b = pred == yy
        n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
        row.update(crx_only_correct=n01, other_only_correct=n10,
                   mcnemar_p=binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
    out[name] = row
print(json.dumps(out, indent=2))
(root.parent / "grouped_model_comparison.json").write_text(json.dumps(out, indent=2))
