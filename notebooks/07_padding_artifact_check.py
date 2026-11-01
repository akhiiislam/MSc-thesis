# %% [markdown]
# # Padding-artifact check for the CRXNet Grad-CAM border attention
#
# Re-trains CRXNet (same architecture, recipe, duplicate groups, group-aware test fold and 10-fold StratifiedGroupKFold
# split, seed 42, as `Updated CRXNet` Version 7) on the first three grouped folds, **saves the weights**, and tests whether
# the border/top-row over-attention found by Grad-CAM survives when the image is reflect-, replicate- or zero-padded and the
# CAM is cropped back. No dataset file is modified; everything is written to /kaggle/working.
#
# Dataset (mounted read-only): https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1

# %% [code]
import os, sys, json, math, random, time, warnings, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
T0 = time.time()

SMOKE = os.environ.get("CRX_SMOKE", "0") == "1"
RUN_NAME = "Padding_Artifact_Check"
DATASET_ROOT = Path(os.environ.get(
    "CRX_DATA", "/kaggle/input/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes"))
OUT = Path(os.environ.get("CRX_OUT", f"/kaggle/working/artifacts/{RUN_NAME}"))
for sub in ("folds", "figures", "tables"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64 if SMOKE else 224
BATCH_SIZE = 32
EPOCHS = 2 if SMOKE else 30
PATIENCE, MIN_DELTA = 6, 1e-4
# Early stopping may only start counting after MIN_EPOCHS. In the previous run 3 of 30 folds stopped at epochs
# 12-14 (still in the noisy early phase while the cosine LR was high) and collapsed to 76-81% accuracy.
MIN_EPOCHS = 1 if SMOKE else 15
N_FOLDS = 3 if SMOKE else 10
MAIN_SEEDS = (42,) if SMOKE else (42, 43, 44)
RUN_BASELINE = True          # ResNet-18 from scratch, seed 42
RUN_LS_ABLATION = True       # label smoothing 0.0, seed 42
GRADCAM_SEEDS = (42,)        # Grad-CAM analyses run for the main model with these seeds
GC_PER_CLASS_PER_FOLD = 2 if SMOKE else 8
N_BOOT = 50 if SMOKE else 1000
GROUP_HAMMING = 10           # near-duplicate threshold on a 256-bit difference hash
TEST_SPLITS = 7              # one group-aware fold (~14.3%) is the fixed held-out test set
INNER_SPLITS = 10            # one group-aware fold (~10%) of each fit set is the inner validation set
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
if not SMOKE:
    assert USE_CUDA, "Enable a Kaggle GPU accelerator (T4 x2) before running."
print("device", DEVICE, "| smoke", SMOKE, "| out", OUT)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if USE_CUDA:
        torch.cuda.manual_seed_all(seed)
        # speed over bitwise determinism: the first run (deterministic cuDNN) took ~19 min/fold, which
        # would not fit 12 h; seeds still fix initialisation, splits and shuffling
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# %% [markdown]
# ## 1. Data index, cached preprocessing and near-duplicate audit

# %% [code]
suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
paths = sorted(p for p in DATASET_ROOT.rglob("*") if p.suffix.lower() in suffixes)
if not paths:
    raise FileNotFoundError(f"No images under {DATASET_ROOT}")
class_names = sorted({p.parent.name for p in paths})
cid = {c: i for i, c in enumerate(class_names)}
y_all = np.array([cid[p.parent.name] for p in paths], dtype=np.int64)
K = len(class_names)
assert K == 9, f"expected 9 classes, found {K}"
N = len(paths)
print(N, "images;", np.bincount(y_all).tolist())


def load_one(p):
    raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Unreadable image: {p}")
    small = cv2.resize(raw, (17, 16), interpolation=cv2.INTER_AREA)   # 16 rows x 17 cols
    dhash = np.packbits((small[:, 1:] > small[:, :-1]).ravel())       # 256-bit difference hash
    img = cv2.medianBlur(raw, 3)
    img = cv2.GaussianBlur(img, (3, 3), 1)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img, dhash


with ThreadPoolExecutor(max_workers=4) as ex:
    loaded = list(ex.map(load_one, paths))
X_u8 = np.stack([a for a, _ in loaded])
H = np.stack([h for _, h in loaded])
del loaded
print("cached", X_u8.shape, X_u8.dtype, f"{X_u8.nbytes/1e6:.0f} MB", f"| {time.time()-T0:.0f}s")

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_block(a, b):
    return POP[np.bitwise_xor(a[:, None, :], b[None, :, :])].sum(2, dtype=np.int32)


nn_dist = np.zeros(N, dtype=np.int32)
pairs = []
for s in range(0, N, 256):
    d = hamming_block(H[s:s + 256], H)
    for r in range(d.shape[0]):
        d[r, s + r] = 9999
    nn_dist[s:s + 256] = d.min(1)
    ii, jj = np.where(d <= GROUP_HAMMING)
    pairs.extend((int(a) + s, int(b), int(d[a, b])) for a, b in zip(ii, jj) if a + s < b)

def build_groups(thr):
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, d in pairs:
        if d <= thr:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(N)])
    _, grp = np.unique(roots, return_inverse=True)
    return grp


# tighten the threshold if chaining produces an implausibly large "duplicate" group (> 1% of images)
used_thr = GROUP_HAMMING
for thr in (GROUP_HAMMING, 5, 2, 0):
    groups = build_groups(thr)
    gsize = np.bincount(groups)
    used_thr = thr
    if gsize.max() <= max(5, 0.01 * N):
        break
conflict = sum(1 for a, b, d in pairs if d <= used_thr and y_all[a] != y_all[b])
dup_report = {
    "n_images": N, "hash": "256-bit dHash on raw grayscale", "requested_threshold_hamming": GROUP_HAMMING,
    "used_threshold_hamming": used_thr,
    "pairs_le_0": int(sum(1 for *_, d in pairs if d == 0)),
    "pairs_le_5": int(sum(1 for *_, d in pairs if d <= 5)),
    "pairs_le_10": len(pairs),
    "label_conflicting_pairs_at_used_threshold": int(conflict),
    "n_groups": int(len(gsize)), "images_in_multi_image_groups": int((gsize[groups] > 1).sum()),
    "largest_group": int(gsize.max()),
}
# leakage that a plain stratified K-fold would have had: images with a near-duplicate in another fold
from sklearn.model_selection import StratifiedKFold
naive_fold = np.zeros(N, dtype=int)
for f, (_, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(np.zeros(N), y_all)):
    naive_fold[te] = f
cross = np.zeros(N, dtype=bool)
for a, b, d in pairs:
    if d <= used_thr and naive_fold[a] != naive_fold[b]:
        cross[a] = cross[b] = True
dup_report["images_with_near_duplicate_in_other_naive_fold"] = int(cross.sum())
dup_report["fraction_naive_leaky"] = float(cross.mean())
(OUT / "duplicate_audit.json").write_text(json.dumps(dup_report, indent=2))
print(json.dumps(dup_report, indent=2))

fig, ax = plt.subplots(figsize=(4.2, 2.8), constrained_layout=True)
ax.hist(np.clip(nn_dist, 0, 60), bins=61, color="#1f77b4")
ax.axvline(used_thr + 0.5, color="r", ls="--", label=f"group threshold ({used_thr})")
ax.set(xlabel="nearest-neighbour Hamming distance (256-bit dHash, clipped at 60)", ylabel="images", yscale="log")
ax.legend(fontsize=7)
fig.savefig(OUT / "figures" / "duplicate_nn_distance.png", dpi=300)
plt.close(fig)

# %% [markdown]
# ## 2. Group-aware splits, model, training

# %% [code]
all_idx = np.arange(N)
rest_idx, test_idx = next(iter(StratifiedGroupKFold(
    TEST_SPLITS, shuffle=True, random_state=42).split(all_idx, y_all, groups)))
dev_idx = rest_idx
assert not (set(groups[dev_idx]) & set(groups[test_idx])), "group leakage between dev and test"
split_report = {"dev": int(len(dev_idx)), "test": int(len(test_idx)),
                "test_class_counts": np.bincount(y_all[test_idx], minlength=K).tolist()}
(OUT / "split_report.json").write_text(json.dumps(split_report, indent=2))
print(split_report)

X_dev = torch.from_numpy(X_u8).to(DEVICE)
Y_dev = torch.from_numpy(y_all).to(DEVICE)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class SmootherCRXNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.s1 = nn.Sequential(ResidualBlock(32, 32), ResidualBlock(32, 32))
        self.s2 = nn.Sequential(ResidualBlock(32, 64, 2), ResidualBlock(64, 64))
        self.s3 = nn.Sequential(ResidualBlock(64, 128, 2), ResidualBlock(128, 128))
        self.s4 = nn.Sequential(ResidualBlock(128, 256, 2), ResidualBlock(256, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.35), nn.Linear(256, K))

    def forward(self, x):
        return self.head(self.s4(self.s3(self.s2(self.s1(self.stem(x))))))


class ResNet18Scratch(nn.Module):
    """Standard ResNet-18 layout (7x7 stem, max-pool, [2,2,2,2] basic blocks), random init."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        cfg, layers, cin = [(64, 1), (128, 2), (256, 2), (512, 2)], [], 64
        for cout, stride in cfg:
            layers += [ResidualBlock(cin, cout, stride), ResidualBlock(cout, cout)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, K))

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


def make_model(arch):
    m = (SmootherCRXNet() if arch == "crx" else ResNet18Scratch()).to(DEVICE)
    return m.to(memory_format=torch.channels_last)


def make_batch(idx, augment):
    x = X_dev[idx].float().div_(127.5).sub_(1.0).unsqueeze(1)
    if augment:
        flip = torch.rand(len(idx), device=DEVICE) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    return x.repeat(1, 3, 1, 1).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict_logits(model, idx, bs=256):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        b = torch.as_tensor(idx[s:s + bs], device=DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
            out.append(model(make_batch(b, False)).float().cpu())
    return torch.cat(out).numpy()


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_model(arch, fit_idx, sel_idx, mon_idx, seed, ls):
    set_seed(seed)
    model = make_model(arch)
    crit = nn.CrossEntropyLoss(label_smoothing=ls)
    opt = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_CUDA)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, stale, hist = -1.0, None, 0, 0, []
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
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(b); tc += (lg.argmax(1) == yb).sum().item(); tn += len(b)
        sched.step()
        sel_lg = predict_logits(model, sel_idx)
        sel_f1 = f1_score(y_all[sel_idx], sel_lg.argmax(1), average="macro", zero_division=0)
        sel_loss = float(F.cross_entropy(torch.from_numpy(sel_lg), torch.from_numpy(y_all[sel_idx])))
        mon_lg = predict_logits(model, mon_idx)       # monitoring only (never used for selection)
        mon_loss = float(F.cross_entropy(torch.from_numpy(mon_lg), torch.from_numpy(y_all[mon_idx])))
        hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=tc / tn, sel_loss=sel_loss, sel_f1=sel_f1,
                         mon_loss=mon_loss, mon_acc=float((mon_lg.argmax(1) == y_all[mon_idx]).mean())))
        if sel_f1 > best + MIN_DELTA:
            best, best_ep, stale = sel_f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep > MIN_EPOCHS:
            stale += 1              # patience is only consumed after the warm-up epochs
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best_ep, ep


# %% [code]
def grad_cam(model, x, cls):
    """Grad-CAM of the last residual block of stage s4 at native (stride-8) resolution."""
    acts = []
    layer = model.s4[-1]
    handle = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    model.eval()
    with torch.enable_grad():
        logits = model(x)
        a = acts[0]
        g = torch.autograd.grad(logits.gather(1, cls[:, None]).sum(), a)[0]
    handle.remove()
    cam = torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1)).detach()
    mn = cam.flatten(1).min(1)[0][:, None, None]
    mx = cam.flatten(1).max(1)[0][:, None, None]
    return (cam - mn) / (mx - mn + 1e-8)                         # (B, h, w) in [0, 1]


def cells_to_image(mask_cells):
    return F.interpolate(mask_cells[:, None].float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")[:, 0] > 0.5


@torch.no_grad()
def probs_of(model, x, cls=None):
    model.eval()
    with torch.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
        p = torch.softmax(model(x).float(), 1)
    return p if cls is None else p.gather(1, cls[:, None])[:, 0]


def region_masks():
    S = IMAGE_SIZE
    yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    b = max(1, int(0.10 * S))
    border = (yy < b) | (yy >= S - b) | (xx < b) | (xx >= S - b)
    top = yy < int(0.20 * S)
    center = (yy >= int(0.20 * S)) & (yy < int(0.85 * S)) & (xx >= int(0.20 * S)) & (xx < int(0.80 * S))
    return {"border10": border, "top20": top, "center": center}


REGIONS = {k: v.to(DEVICE) for k, v in region_masks().items()}
FRACS = np.linspace(0, 1, 11)


# %% [markdown]
# ## 3. Padding-artifact check
#
# The Version-7 Grad-CAM tests found CAM mass concentrated at the image border and top rows. A CNN with zero-padded
# convolutions can respond to the image *edge itself* (the padding boundary), independent of image content. To separate
# that artefact from content-driven (shortcut) attention, every fold model is explained four ways on its own
# out-of-fold images:
#
# * `none`      - the standard 224x224 input (what the paper reports);
# * `reflect`   - the image reflect-padded by 48 px on every side, CAM cropped back to the original 224x224 region;
# * `replicate` - same with edge replication;
# * `zero`      - same with constant (zero) padding.
#
# If the border over-attention is mostly a padding artefact, its mass ratio should fall clearly once the original image
# border is an interior region. If it stays high, the network attends to border *content* (frames, markers, letterboxing).
# Blank (all-zero) inputs are also explained as a control for the intrinsic edge bias of the network.

# %% [code]
PAD = 48
VARIANTS = ("none", "reflect", "replicate", "zero")
SEED = 42
FOLDS_TO_RUN = (1, 2) if SMOKE else (1, 2, 3)
(OUT / "weights").mkdir(parents=True, exist_ok=True)


def cam_unnorm(model, x, cls):
    """Un-normalised ReLU Grad-CAM of the last residual block of stage s4 (shares are scale free)."""
    acts = []
    handle = model.s4[-1].register_forward_hook(lambda m, i, o: acts.append(o))
    model.eval()
    with torch.enable_grad():
        logits = model(x)
        a = acts[0]
        g = torch.autograd.grad(logits.gather(1, cls[:, None]).sum(), a)[0]
    handle.remove()
    return torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1)).detach()


def pad_input(x, mode, P=PAD):
    if mode == "none":
        return x
    if mode == "zero":
        return F.pad(x, (P, P, P, P), mode="constant", value=0.0)
    return F.pad(x, (P, P, P, P), mode=mode)


def explain(model, x, cls, mode):
    """CAM cells (B, h, w) covering exactly the original image region, plus the share of mass in the added pad strip."""
    cam = cam_unnorm(model, pad_input(x, mode), cls)
    if mode == "none":
        return cam, torch.zeros(len(x), device=cam.device)
    stride = (IMAGE_SIZE + 2 * PAD) // cam.shape[-1]
    assert PAD % stride == 0, (PAD, stride)
    c0, n = PAD // stride, IMAGE_SIZE // stride
    inner = cam[:, c0:c0 + n, c0:c0 + n]
    tot = cam.flatten(1).sum(1) + 1e-8
    pad_share = 1.0 - inner.flatten(1).sum(1) / tot
    return inner, pad_share


def region_ratios(cells):
    up = F.interpolate(cells[:, None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[:, 0]
    mass = up.flatten(1).sum(1) + 1e-8
    out = {k: ((up * m).flatten(1).sum(1) / mass) / m.float().mean() for k, m in REGIONS.items()}
    return out, up


def analyse(model, idx, f):
    rows, sums, cnt = [], {v: torch.zeros(IMAGE_SIZE, IMAGE_SIZE, device=DEVICE) for v in VARIANTS}, 0
    for s in range(0, len(idx), 32):
        b = torch.as_tensor(idx[s:s + 32], device=DEVICE)
        x = make_batch(b, False)
        yb = Y_dev[b]
        with torch.no_grad():
            pred = model(x).argmax(1)
        for mode in VARIANTS:
            cells, pad_share = explain(model, x, pred, mode)
            ratios, up = region_ratios(cells)
            with torch.no_grad():
                pred_pad = model(pad_input(x, mode)).argmax(1)
            sums[mode] += (up / (up.flatten(1).sum(1)[:, None, None] + 1e-8)).sum(0)
            for r in range(len(b)):
                rows.append({"fold": f, "idx": int(idx[s + r]), "variant": mode, "label": int(yb[r]),
                             "pred": int(pred[r]), "pred_on_variant": int(pred_pad[r]),
                             "border10": float(ratios["border10"][r]), "top20": float(ratios["top20"][r]),
                             "center": float(ratios["center"][r]), "pad_strip_share": float(pad_share[r])})
        cnt += len(b)
    mean_maps = {v: (sums[v] / cnt).cpu().numpy() for v in VARIANTS}
    # control: blank inputs, one per class
    blank = torch.zeros(K, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE).contiguous(memory_format=torch.channels_last)
    ctrl = []
    for mode in VARIANTS:
        cells, _ = explain(model, blank, torch.arange(K, device=DEVICE), mode)
        ratios, _ = region_ratios(cells)
        ctrl.append({"fold": f, "variant": mode, **{k: float(v.mean()) for k, v in ratios.items()}})
    return pd.DataFrame(rows), mean_maps, pd.DataFrame(ctrl)


folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(
    dev_idx, y_all[dev_idx], groups[dev_idx]))
all_rows, all_ctrl, all_maps, fold_acc = [], [], {v: [] for v in VARIANTS}, {}
for f in FOLDS_TO_RUN:
    tr_l, cv_l = folds[f - 1]
    fit_all, cv_idx = dev_idx[tr_l], dev_idx[cv_l]
    assert not (set(groups[fit_all]) & set(groups[cv_idx])), "group leakage inside CV"
    inner = list(StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=SEED + f).split(
        fit_all, y_all[fit_all], groups[fit_all]))[0]
    fit_idx, sel_idx = fit_all[inner[0]], fit_all[inner[1]]
    t1 = time.time()
    model, hist, best_ep, last_ep = train_model("crx", fit_idx, sel_idx, cv_idx, SEED, 0.05)
    torch.save(model.state_dict(), OUT / "weights" / f"crx_ls05_s{SEED}_f{f:02d}.pt")
    cv_lg = predict_logits(model, cv_idx)
    fold_acc[f] = float(accuracy_score(y_all[cv_idx], cv_lg.argmax(1)))
    print(f"fold {f}: acc={fold_acc[f]:.4f} best_ep={best_ep}/{last_ep} train {time.time()-t1:.0f}s", flush=True)
    rows, maps, ctrl = analyse(model, cv_idx, f)
    all_rows.append(rows); all_ctrl.append(ctrl)
    for v in VARIANTS:
        all_maps[v].append(maps[v])
    rows.to_csv(OUT / "tables" / f"padding_check_fold{f:02d}.csv", index=False)
    print(rows.groupby("variant")[["border10", "top20", "center"]].mean().round(3), flush=True)
    del model
    if USE_CUDA:
        torch.cuda.empty_cache()

# %% [markdown]
# ## 4. Summary

# %% [code]
res = pd.concat(all_rows, ignore_index=True)
ctrl = pd.concat(all_ctrl, ignore_index=True)
res.to_csv(OUT / "tables" / "padding_check_images.csv", index=False)
ctrl.to_csv(OUT / "tables" / "padding_check_blank_control.csv", index=False)
rng = np.random.default_rng(0)


def boot_ci(a, n=2000):
    m = [rng.choice(a, len(a)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


summary = {"pad_px": PAD, "folds": list(FOLDS_TO_RUN), "fold_accuracy": fold_acc,
           "n_images": int((res.variant == "none").sum()), "variants": {}}
base = res[res.variant == "none"].set_index(["fold", "idx"])
for v in VARIANTS:
    d = res[res.variant == v]
    fold_means = d.groupby("fold")[["border10", "top20", "center"]].mean()
    entry = {"border10_mean": float(d.border10.mean()), "border10_sd_over_folds": float(fold_means.border10.std(ddof=1)) if len(fold_means) > 1 else None,
             "top20_mean": float(d.top20.mean()), "center_mean": float(d.center.mean()),
             "frac_border_gt1": float((d.border10 > 1).mean()), "frac_top_gt1": float((d.top20 > 1).mean()),
             "pad_strip_share_mean": float(d.pad_strip_share.mean()),
             "accuracy_on_variant": float((d.pred_on_variant == d.label).mean()),
             "pred_unchanged": float((d.pred_on_variant == d.pred).mean())}
    if v != "none":
        dd = d.set_index(["fold", "idx"])
        for k in ("border10", "top20", "center"):
            diff = (dd[k] - base[k]).to_numpy()
            entry[f"{k}_change_vs_none"] = float(diff.mean())
            entry[f"{k}_change_ci95"] = boot_ci(diff)
    summary["variants"][v] = entry
summary["blank_control"] = ctrl.groupby("variant")[["border10", "top20", "center"]].mean().round(4).to_dict("index")
(OUT / "padding_check_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# %% [code]
fig, axs = plt.subplots(1, 5, figsize=(12.5, 2.6), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1]})
w = 0.26
for j, (k, lab) in enumerate((("border10", "outer border"), ("top20", "top rows"), ("center", "centre"))):
    vals = [summary["variants"][v][f"{k}_mean"] for v in VARIANTS]
    axs[0].bar(np.arange(len(VARIANTS)) + (j - 1) * w, vals, w, label=lab)
axs[0].axhline(1, color="k", ls="--", lw=0.8)
axs[0].set_xticks(range(len(VARIANTS))); axs[0].set_xticklabels(VARIANTS, fontsize=8)
axs[0].set_ylabel("CAM mass / area share"); axs[0].legend(fontsize=7)
vmax = max(float(np.mean(all_maps[v], 0).max()) for v in VARIANTS)
for ax, v in zip(axs[1:], VARIANTS):
    ax.imshow(np.mean(all_maps[v], 0), cmap="inferno", vmin=0, vmax=vmax)
    ax.set_title(f"mean CAM: {v}", fontsize=8); ax.axis("off")
fig.savefig(OUT / "figures" / "padding_check.png", dpi=250)
plt.close(fig)

mlflow_payload = {"experiment": "CRXNet_padding_artifact_check",
                  "params": {"seed": SEED, "folds": list(FOLDS_TO_RUN), "pad_px": PAD, "image_size": IMAGE_SIZE},
                  "metrics": {f"{v}_{k}": summary["variants"][v][f"{k}_mean"]
                              for v in VARIANTS for k in ("border10", "top20", "center")}}
(OUT / "mlflow_ingest.json").write_text(json.dumps(mlflow_payload, indent=2))
print("done", f"{time.time()-T0:.0f}s")
