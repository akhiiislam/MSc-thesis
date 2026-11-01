# %% [markdown]
# # PulmoX-Net on the same leakage-aware grouped folds as CRXNet
#
# Controlled comparison for the CRXNet paper. PulmoX-Net (Xception + SE, Wu et al. 2026) is re-trained with the
# training recipe published in its paper (299x299, Adam 1e-3, ReduceLROnPlateau, dropout 0.5, 25 epochs,
# flip/rotation/zoom/shift augmentation, random initialisation) on **exactly** the duplicate-grouped folds used by the
# `Updated CRXNet` notebook (Version 7): same 256-bit dHash groups (Hamming <= 10), same group-aware 897-image test
# fold, same 10 StratifiedGroupKFold folds (seed 42) and the same inner validation splits.
#
# Dataset (mounted read-only): https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1
# Nothing is written to the input directory; all outputs go to /kaggle/working.

# %% [code]
import os, json, time, random, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
T0 = time.time()

SMOKE = os.environ.get("CRX_SMOKE", "0") == "1"
RUN_NAME = "PulmoXNet_GroupedCV"
DATASET_ROOT = Path(os.environ.get(
    "CRX_DATA", "/kaggle/input/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes"))
if not DATASET_ROOT.exists() and Path("/kaggle/input").exists():
    cands = [p for p in Path("/kaggle/input").rglob("*") if p.is_dir() and p.name.startswith("00 ")]
    if cands:
        DATASET_ROOT = cands[0].parent
OUT = Path(os.environ.get("CRX_OUT", f"/kaggle/working/artifacts/{RUN_NAME}"))
(OUT / "folds").mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64 if SMOKE else 299          # PulmoX-Net input resolution
BATCH_SIZE = 32
EPOCHS = 2 if SMOKE else 25
N_FOLDS = 3 if SMOKE else 10
SEED = 42
GROUP_HAMMING = 10
TEST_SPLITS = 7
INNER_SPLITS = 10
N_BOOT = 50 if SMOKE else 1000
TIME_BUDGET_S = 11.0 * 3600
FOLD_MARGIN_S = 1800
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
if not SMOKE:
    assert USE_CUDA, "Enable a Kaggle GPU accelerator before running."
print("device", DEVICE, "| smoke", SMOKE, "| data", DATASET_ROOT, "| out", OUT)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if USE_CUDA:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# %% [markdown]
# ## 1. Data, identical duplicate groups and identical splits

# %% [code]
suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
paths = sorted(p for p in DATASET_ROOT.rglob("*") if p.suffix.lower() in suffixes)
assert paths, f"No images under {DATASET_ROOT}"
class_names = sorted({p.parent.name for p in paths})
cid = {c: i for i, c in enumerate(class_names)}
y_all = np.array([cid[p.parent.name] for p in paths], dtype=np.int64)
K = len(class_names)
assert K == 9, K
N = len(paths)
print(N, "images;", np.bincount(y_all).tolist())


def load_one(p):
    raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Unreadable image: {p}")
    small = cv2.resize(raw, (17, 16), interpolation=cv2.INTER_AREA)
    dhash = np.packbits((small[:, 1:] > small[:, :-1]).ravel())       # identical to the CRXNet notebook
    img = cv2.medianBlur(raw, 3)                                       # PulmoX-Net preprocessing
    img = cv2.GaussianBlur(img, (3, 3), 1)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img, dhash


with ThreadPoolExecutor(max_workers=4) as ex:
    loaded = list(ex.map(load_one, paths))
X_u8 = np.stack([a for a, _ in loaded])
H = np.stack([h for _, h in loaded])
del loaded
print("cached", X_u8.shape, f"{X_u8.nbytes/1e6:.0f} MB | {time.time()-T0:.0f}s")

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
pairs = []
for s in range(0, N, 256):
    d = POP[np.bitwise_xor(H[s:s + 256][:, None, :], H[None, :, :])].sum(2, dtype=np.int32)
    for r in range(d.shape[0]):
        d[r, s + r] = 9999
    ii, jj = np.where(d <= GROUP_HAMMING)
    pairs.extend((int(a) + s, int(b), int(d[a, b])) for a, b in zip(ii, jj) if a + s < b)


def build_groups(thr):
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, dd in pairs:
        if dd <= thr:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    _, grp = np.unique(np.array([find(i) for i in range(N)]), return_inverse=True)
    return grp


used_thr = GROUP_HAMMING
for thr in (GROUP_HAMMING, 5, 2, 0):
    groups = build_groups(thr)
    used_thr = thr
    if np.bincount(groups).max() <= max(5, 0.01 * N):
        break
print("groups", len(np.unique(groups)), "threshold", used_thr)

all_idx = np.arange(N)
dev_idx, test_idx = next(iter(StratifiedGroupKFold(TEST_SPLITS, shuffle=True, random_state=42).split(
    all_idx, y_all, groups)))
folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(
    dev_idx, y_all[dev_idx], groups[dev_idx]))
split_check = {"n_groups": int(len(np.unique(groups))), "dev": int(len(dev_idx)), "test": int(len(test_idx)),
               "cv_fold_sizes": [int(len(c)) for _, c in folds]}
# Version 7 of the CRXNet notebook produced dev 5846, test 897 and these fold sizes; equality confirms identical folds
V7_FOLD_SIZES = [526, 682, 555, 606, 484, 524, 646, 564, 572, 687]
split_check["identical_to_crxnet_v7"] = (not SMOKE) and split_check["cv_fold_sizes"] == V7_FOLD_SIZES \
    and split_check["dev"] == 5846 and split_check["test"] == 897
(OUT / "split_check.json").write_text(json.dumps(split_check, indent=2))
print(split_check)

X_dev = torch.from_numpy(X_u8).to(DEVICE)
Y_dev = torch.from_numpy(y_all).to(DEVICE)

# %% [markdown]
# ## 2. PulmoX-Net (Xception + SE) and the published training recipe

# %% [code]
class SeparableConv2d(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(cin, cin, k, stride, k // 2, groups=cin, bias=False)
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.pointwise(self.depthwise(x)))


class XceptionBlock(nn.Module):
    def __init__(self, cin, cout, reps, stride=1, start_relu=True):
        super().__init__()
        layers, ch = [], cin
        for i in range(reps):
            if i > 0 or start_relu:
                layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(ch, cout)); ch = cout
        if stride != 1:
            layers.append(nn.MaxPool2d(3, stride, 1))
        self.rep = nn.Sequential(*layers)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                     if cin != cout or stride != 1 else nn.Identity())

    def forward(self, x):
        return self.rep(x) + self.skip(x)


class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch // r, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(ch // r, ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.att(x)


class PulmoXNet(nn.Module):
    """Xception entry / 3 downsampling blocks / 8 middle blocks / exit flow, SE on the 2048-ch map, GAP, dropout."""
    def __init__(self, num_classes=9, dropout=0.5):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(3, 32, 3, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                   nn.Conv2d(32, 64, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.block1 = XceptionBlock(64, 128, 2, 2, start_relu=False)
        self.block2 = XceptionBlock(128, 256, 2, 2)
        self.block3 = XceptionBlock(256, 728, 2, 2)
        self.middle = nn.Sequential(*[XceptionBlock(728, 728, 3) for _ in range(8)])
        self.exit_block = XceptionBlock(728, 1024, 2, 2)
        self.exit = nn.Sequential(nn.ReLU(inplace=True), SeparableConv2d(1024, 1536), nn.ReLU(inplace=True),
                                  SeparableConv2d(1536, 2048))
        self.se = SEBlock(2048)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(2048, num_classes))

    def forward(self, x):
        x = self.middle(self.block3(self.block2(self.block1(self.entry(x)))))
        return self.head(self.se(self.exit(self.exit_block(x))))


def make_batch(idx, augment):
    x = X_dev[idx].float().div_(255.0).unsqueeze(1)                    # PulmoX-Net scales to [0, 1]
    if augment:                                                        # flip, +-15 deg, zoom 0.8-1.2, shift <= 10 %
        n = len(idx)
        ang = (torch.rand(n, device=DEVICE) * 2 - 1) * (15 * np.pi / 180)
        zoom = 0.8 + 0.4 * torch.rand(n, device=DEVICE)
        tx, ty = [(torch.rand(n, device=DEVICE) * 2 - 1) * 0.2 for _ in range(2)]   # 10 % of width = 0.2 in [-1,1]
        flip = torch.where(torch.rand(n, device=DEVICE) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(ang) / zoom, torch.sin(ang) / zoom
        theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return x.repeat(1, 3, 1, 1).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict_logits(model, idx, bs=128):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        b = torch.as_tensor(idx[s:s + bs], device=DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
            out.append(model(make_batch(b, False)).float().cpu())
    return torch.cat(out).numpy()


def train_model(fit_idx, sel_idx, mon_idx, seed):
    set_seed(seed)
    model = PulmoXNet(K).to(DEVICE).to(memory_format=torch.channels_last)
    crit = nn.CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_CUDA)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, hist = float("inf"), None, 0, []
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.as_tensor(fit_idx)[torch.randperm(len(fit_idx), generator=gen)].to(DEVICE)
        tl = tc = tn = 0
        for s in range(0, len(perm), BATCH_SIZE):
            b = perm[s:s + BATCH_SIZE]
            if len(b) < 2:
                continue
            x, yb = make_batch(b, True), Y_dev[b]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
                lg = model(x)
                loss = crit(lg, yb)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(b); tc += (lg.argmax(1) == yb).sum().item(); tn += len(b)
        sel_lg = predict_logits(model, sel_idx)
        sel_loss = float(F.cross_entropy(torch.from_numpy(sel_lg), torch.from_numpy(y_all[sel_idx])))
        sched.step(sel_loss)                               # ReduceLROnPlateau on validation loss, as published
        mon_lg = predict_logits(model, mon_idx)            # scored fold, monitoring only (never used for selection)
        hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=tc / tn, sel_loss=sel_loss,
                         sel_acc=float((sel_lg.argmax(1) == y_all[sel_idx]).mean()),
                         mon_loss=float(F.cross_entropy(torch.from_numpy(mon_lg), torch.from_numpy(y_all[mon_idx]))),
                         mon_acc=float((mon_lg.argmax(1) == y_all[mon_idx]).mean()),
                         lr=opt.param_groups[0]["lr"]))
        if sel_loss < best:                               # best-validation-loss checkpoint, as published
            best, best_ep = sel_loss, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best_ep


n_params = sum(p.numel() for p in PulmoXNet(K).parameters())
print(f"PulmoX-Net parameters: {n_params:,}")

# %% [markdown]
# ## 3. Ten grouped folds (seed 42)

# %% [code]
for f, (tr_l, cv_l) in enumerate(folds, 1):
    tag = f"pulmox_s{SEED}_f{f:02d}"
    cache = OUT / "folds" / f"{tag}.npz"
    if cache.exists():
        print("cached", tag); continue
    if time.time() - T0 > TIME_BUDGET_S - FOLD_MARGIN_S:
        print(f"TIME BUDGET reached before {tag}", flush=True); break
    fit_all, cv_idx = dev_idx[tr_l], dev_idx[cv_l]
    assert not (set(groups[fit_all]) & set(groups[cv_idx])), "group leakage inside CV"
    inner = list(StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=SEED + f).split(
        fit_all, y_all[fit_all], groups[fit_all]))[0]
    fit_idx, sel_idx = fit_all[inner[0]], fit_all[inner[1]]
    t1 = time.time()
    model, hist, best_ep = train_model(fit_idx, sel_idx, cv_idx, SEED)
    cv_lg, sel_lg, te_lg = predict_logits(model, cv_idx), predict_logits(model, sel_idx), predict_logits(model, test_idx)
    np.savez_compressed(cache, cv_idx=cv_idx, cv_logits=cv_lg, sel_idx=sel_idx, sel_logits=sel_lg,
                        test_idx=test_idx, test_logits=te_lg, best_epoch=best_ep, epochs=EPOCHS, n_fit=len(fit_idx))
    hist.to_csv(OUT / "folds" / f"{tag}_history.csv", index=False)
    acc = accuracy_score(y_all[cv_idx], cv_lg.argmax(1))
    f1 = f1_score(y_all[cv_idx], cv_lg.argmax(1), average="macro", zero_division=0)
    print(f"{tag}: acc={acc:.4f} f1={f1:.4f} best_ep={best_ep}/{EPOCHS} {time.time()-t1:.0f}s | total {time.time()-T0:.0f}s",
          flush=True)
    del model
    if USE_CUDA:
        torch.cuda.empty_cache()

# %% [markdown]
# ## 4. OOF metrics, calibration, intervals, test-fold results

# %% [code]
def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(lg, y):
    nll = lambda logT: float(F.cross_entropy(torch.from_numpy(lg / np.exp(logT)), torch.from_numpy(y)))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1); ok = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def metrics(y, p):
    pred = p.argmax(1)
    return dict(accuracy=accuracy_score(y, pred), macro_precision=precision_score(y, pred, average="macro", zero_division=0),
                macro_recall=recall_score(y, pred, average="macro", zero_division=0),
                macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                macro_auc=roc_auc_score(y, p, multi_class="ovr", average="macro"), ece=ece(p, y),
                brier=float(((p - np.eye(K)[y]) ** 2).sum(1).mean()),
                nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()))


files = sorted((OUT / "folds").glob("pulmox_s42_f*.npz"))
files = [f for f in files if not f.name.endswith("_history.csv")]
oof_idx, oof_raw, oof_cal, fold_rows, test_accs, Ts = [], [], [], [], [], []
for fpath in files:
    d = np.load(fpath)
    T = fit_T(d["sel_logits"], y_all[d["sel_idx"]]); Ts.append(T)
    oof_idx.append(d["cv_idx"]); oof_raw.append(softmax(d["cv_logits"])); oof_cal.append(softmax(d["cv_logits"], T))
    yy = y_all[d["cv_idx"]]
    fold_rows.append(dict(fold=fpath.stem, n_cv=len(yy), best_epoch=int(d["best_epoch"]), T=T,
                          cv_acc=accuracy_score(yy, d["cv_logits"].argmax(1)),
                          cv_f1=f1_score(yy, d["cv_logits"].argmax(1), average="macro", zero_division=0)))
    test_accs.append(accuracy_score(y_all[d["test_idx"]], d["test_logits"].argmax(1)))
oof_idx = np.concatenate(oof_idx); P_raw = np.concatenate(oof_raw); P_cal = np.concatenate(oof_cal)
y_oof = y_all[oof_idx]
np.savez_compressed(OUT / "pulmox_oof.npz", idx=oof_idx, p_raw=P_raw, p_cal=P_cal, y=y_oof)
pd.DataFrame(fold_rows).to_csv(OUT / "pulmox_fold_metrics.csv", index=False)

rng = np.random.default_rng(0)
g_oof = groups[oof_idx]; ug = np.unique(g_oof); members = {g: np.where(g_oof == g)[0] for g in ug}
boot = []
for _ in range(N_BOOT):
    take = np.concatenate([members[g] for g in rng.choice(ug, len(ug), replace=True)])
    boot.append((accuracy_score(y_oof[take], P_raw[take].argmax(1)),
                 f1_score(y_oof[take], P_raw[take].argmax(1), average="macro", zero_division=0)))
boot = np.array(boot)
summary = {
    "n_folds_done": len(files), "split_check": split_check, "parameters": n_params,
    "oof_raw": metrics(y_oof, P_raw), "oof_calibrated": metrics(y_oof, P_cal),
    "oof_acc_ci": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
    "oof_f1_ci": np.percentile(boot[:, 1], [2.5, 97.5]).tolist(),
    "fold_acc_mean": float(np.mean([r["cv_acc"] for r in fold_rows])),
    "fold_acc_sd": float(np.std([r["cv_acc"] for r in fold_rows], ddof=1)) if len(fold_rows) > 1 else 0.0,
    "test_fold_single_model_acc_mean": float(np.mean(test_accs)),
    "test_fold_single_model_acc_sd": float(np.std(test_accs, ddof=1)) if len(test_accs) > 1 else 0.0,
    "temperatures": Ts, "runtime_min": (time.time() - T0) / 60,
}
(OUT / "pulmox_summary.json").write_text(json.dumps(summary, indent=2))
(OUT / "mlflow_ingest.json").write_text(json.dumps({
    "experiment": RUN_NAME,
    "params": {"epochs": EPOCHS, "folds": N_FOLDS, "seed": SEED, "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE,
               "optimizer": "Adam lr1e-3 wd1e-4", "scheduler": "ReduceLROnPlateau(0.1, 5)", "group_hamming": GROUP_HAMMING},
    "metrics": {**{f"oof_raw_{k}": v for k, v in summary["oof_raw"].items()},
                **{f"oof_cal_{k}": v for k, v in summary["oof_calibrated"].items()},
                "test_fold_acc_mean": summary["test_fold_single_model_acc_mean"]}}, indent=2))
print(json.dumps(summary, indent=2))
print(f"DONE in {(time.time()-T0)/60:.1f} min; outputs in {OUT}")
