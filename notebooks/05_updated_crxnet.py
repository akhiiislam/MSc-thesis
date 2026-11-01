# %% [markdown]
# # Updated CRXNet: leakage-aware CV, calibration, Grad-CAM tests and statistics
#
# Improvements over `CRXNet_cross_validation` (Version 5):
#
# | Area | Previous | This notebook |
# |---|---|---|
# | Leakage | image-level folds, no audit | perceptual-hash near-duplicate audit; **group-aware** splits (`StratifiedGroupKFold`) |
# | Model selection | early stopping on the scored fold | early stopping on a **separate inner validation split**; CV fold used only for scoring |
# | Held-out test | unused | fixed group-aware test set scored by the 10-fold ensemble (same data for every config) |
# | Seeds | 1 | 3 seeds (42, 43, 44) for the main model |
# | Baselines / ablation | none | ResNet-18 (from scratch) baseline; label-smoothing 0 ablation |
# | Calibration | ECE + in-sample-ish temperature scaling | logits stored; **per-fold temperature fitted on the inner validation split**; ECE (equal-width and equal-mass), classwise ECE, Brier, NLL, bootstrap CIs; ablation |
# | Grad-CAM | first image per class, fold 1, visual only | random OOF sample per class from the fold that did not train on it; **border/top over-attention ratios, occlusion tests, deletion/insertion curves vs random** |
# | Statistics | fold t-CI, image bootstrap | **group bootstrap**, Nadeau-Bengio corrected fold CI, seed spread, McNemar + paired bootstrap vs baseline, Wilson CIs |
#
# Revision 2: (i) early stopping only starts counting after 15 epochs (3 of 30 folds had stopped at epochs 12-14 and
# collapsed to 76-81% accuracy); (ii) the 10-model test ensemble is calibrated by averaging temperature-scaled
# log-probabilities instead of probabilities (probability averaging left the ensemble under-confident);
# (iii) calibrated metrics are printed for every config.
#
# The Kaggle input dataset is read-only; everything is written to `/kaggle/working`.
# Dataset: https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1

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
RUN_NAME = "Updated_CRXNet"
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


# %% [markdown]
# ## 3. Calibration, statistics and Grad-CAM helpers

# %% [code]
def fit_temperature(logits, y):
    f = lambda T: float(F.cross_entropy(torch.from_numpy(logits / T), torch.from_numpy(y)))
    return float(minimize_scalar(f, bounds=(0.05, 10.0), method="bounded").x)


def ece_equal_width(conf, correct, n_bins=15):
    edges, ece, mce = np.linspace(0, 1, n_bins + 1), 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def ece_equal_mass(conf, correct, n_bins=15):
    order = np.argsort(conf)
    parts = np.array_split(order, n_bins)
    return float(sum(len(p) / len(conf) * abs(correct[p].mean() - conf[p].mean()) for p in parts if len(p)))


def classwise_ece(p, y, n_bins=15):
    onehot, vals = np.eye(K)[y], []
    for k in range(K):
        pk, ek, e = p[:, k], onehot[:, k], 0.0
        edges = np.linspace(0, 1, n_bins + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (pk > lo) & (pk <= hi)
            if m.any():
                e += m.mean() * abs(ek[m].mean() - pk[m].mean())
        vals.append(e)
    return float(np.mean(vals)), vals


def macro_auc(y, p):
    out = []
    for k in range(K):
        t = (y == k).astype(int)
        if 0 < t.sum() < len(t):
            out.append(roc_auc_score(t, p[:, k]))
    return float(np.mean(out)) if out else float("nan")


def prob_metrics(y, p, with_auc=True):
    pred, conf = p.argmax(1), p.max(1)
    correct = (pred == y).astype(float)
    ew, mce = ece_equal_width(conf, correct)
    return {
        "accuracy": float(correct.mean()), "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "macro_auc": macro_auc(y, p) if with_auc else float("nan"),
        "ece": ew, "ece_equal_mass": ece_equal_mass(conf, correct), "mce": mce,
        "classwise_ece": classwise_ece(p, y)[0],
        "brier": float(((p - np.eye(K)[y]) ** 2).sum(1).mean()),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "mean_conf": float(conf.mean()),
    }


def wilson(k, n, z=1.96):
    ph, den = k / n, 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def group_bootstrap(fn, y, p, grp, n_boot=N_BOOT, seed=0):
    """Resample whole near-duplicate groups; returns percentile 95% CI of fn(y, p)."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(grp, return_inverse=True)
    members = [[] for _ in ug]
    for i, g in enumerate(inv):
        members[g].append(i)
    members = [np.array(m) for m in members]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[g] for g in pick])
        vals.append(fn(y[idx], p[idx]))
    vals = np.array(vals)
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))], vals


def corrected_fold_ci(scores, n_train, n_test):
    """Nadeau-Bengio corrected resampled t interval for k-fold scores."""
    s = np.asarray(scores, float)
    k = len(s)
    var = s.var(ddof=1) * (1.0 / k + n_test / n_train)
    h = stats.t.ppf(0.975, k - 1) * math.sqrt(var)
    return [float(s.mean() - h), float(s.mean() + h)]


# ---- Grad-CAM, occlusion, deletion/insertion ------------------------------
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


def analyze_cam(model, idx, rng):
    """Per-image CAM statistics and occlusion/deletion/insertion tests (one fold model, OOF images)."""
    rows, cams, curves = [], [], []
    for s in range(0, len(idx), 16):
        b = torch.as_tensor(idx[s:s + 16], device=DEVICE)
        x = make_batch(b, False)
        yb = Y_dev[b]
        p0 = probs_of(model, x)
        pred = p0.argmax(1)
        cam = grad_cam(model, x, pred)                            # explain the predicted class
        h, w = cam.shape[1:]
        up = F.interpolate(cam[:, None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[:, 0]
        mass = up.flatten(1).sum(1) + 1e-8
        base_true = p0.gather(1, yb[:, None])[:, 0]
        res = {k: (up * m).flatten(1).sum(1) / mass for k, m in REGIONS.items()}
        # occlusion: grey (0) fill on region / top-15% CAM cells / same number of random cells
        ncell = h * w
        kcell = max(1, int(round(0.15 * ncell)))
        cam_rank = cam.flatten(1).argsort(1, descending=True)
        top_cells = torch.zeros(len(b), ncell, device=DEVICE, dtype=torch.bool)
        top_cells.scatter_(1, cam_rank[:, :kcell], True)
        rnd_cells = torch.zeros_like(top_cells)
        for r in range(len(b)):
            rnd_cells[r, torch.as_tensor(rng.choice(ncell, kcell, replace=False), device=DEVICE)] = True
        occ = {"occl_cam15": cells_to_image(top_cells.view(-1, h, w)),
               "occl_rand15": cells_to_image(rnd_cells.view(-1, h, w))}
        occ.update({f"occl_{k}": m[None].expand(len(b), -1, -1) for k, m in REGIONS.items()})
        occ_p = {}
        for name, m in occ.items():
            xo = x.masked_fill(m[:, None], 0.0)
            po = probs_of(model, xo)
            occ_p[name] = (po.argmax(1) == yb).float()
            occ_p[name + "_ptrue"] = po.gather(1, yb[:, None])[:, 0]
        # deletion / insertion curves (class = predicted) with CAM ranking vs random ranking
        cam_order = cam.flatten(1).argsort(1, descending=True)
        rnd_order = torch.stack([torch.as_tensor(rng.permutation(ncell), device=DEVICE) for _ in range(len(b))])
        for r in range(len(b)):
            entry = {}
            for oname, order in (("cam", cam_order[r]), ("rand", rnd_order[r])):
                dele, ins = [], []
                for fr in FRACS:
                    kk = int(round(fr * ncell))
                    m = torch.zeros(ncell, device=DEVICE, dtype=torch.bool)
                    m[order[:kk]] = True
                    mi = cells_to_image(m.view(1, h, w))
                    xr = x[r:r + 1]
                    dele.append(xr.masked_fill(mi[:, None], 0.0))
                    ins.append(torch.where(mi[:, None], xr, torch.zeros_like(xr)))
                pd_ = probs_of(model, torch.cat(dele), pred[r].repeat(len(FRACS)))
                pi_ = probs_of(model, torch.cat(ins), pred[r].repeat(len(FRACS)))
                entry[f"del_{oname}"] = pd_.cpu().numpy()
                entry[f"ins_{oname}"] = pi_.cpu().numpy()
            curves.append(entry)
        for r in range(len(b)):
            rows.append({"idx": int(idx[s + r]), "label": int(yb[r]), "pred": int(pred[r]),
                         "p_pred": float(p0[r, pred[r]]), "p_true": float(base_true[r]),
                         **{f"mass_{k}": float(res[k][r]) for k in res},
                         **{k: float(v[r]) for k, v in occ_p.items()}})
        cams.append(up.half().cpu().numpy())
    return pd.DataFrame(rows), np.concatenate(cams), curves


# %% [markdown]
# ## 4. Run configurations (resumable: per-fold results are cached in `folds/`)

# %% [code]
CONFIGS = {"crx_ls05": dict(arch="crx", ls=0.05, seeds=MAIN_SEEDS)}
if RUN_LS_ABLATION:
    CONFIGS["crx_ls00"] = dict(arch="crx", ls=0.0, seeds=(42,))
if RUN_BASELINE:
    CONFIGS["resnet18"] = dict(arch="resnet18", ls=0.05, seeds=(42,))

# resume: copy per-fold results from an earlier version of this notebook if its output is attached as input
import shutil
if Path("/kaggle/input").exists():
    for src_dir in Path("/kaggle/input").rglob("Updated_CRXNet"):
        if (src_dir / "folds").is_dir():
            n_copied = 0
            for f_ in (src_dir / "folds").iterdir():
                dst_ = OUT / "folds" / f_.name
                if f_.is_file() and not dst_.exists():
                    shutil.copy2(f_, dst_)
                    n_copied += 1
            print(f"resumed {n_copied} files from {src_dir / 'folds'}")

TIME_BUDGET_S = 10.3 * 3600      # Kaggle stops a commit run at 12 h; keep margin for the analysis cells
FOLD_MARGIN_S = 1500             # do not start a fold that is unlikely to finish inside the budget
cam_tables, cam_arrays, cam_curves = [], [], []
fold_summary = []
# seed 42 of every config first (main, baseline, ablation), so a time-limited session still yields a complete comparison
ORDER = {"crx_ls05": 0, "resnet18": 1, "crx_ls00": 2}
JOBS = sorted([(cname, cfg, seed) for cname, cfg in CONFIGS.items() for seed in cfg["seeds"]],
              key=lambda j: (j[2] != 42, j[2], ORDER[j[0]]))
OUT_OF_TIME = False
for cname, cfg, seed in JOBS:
    if OUT_OF_TIME:
        break
    if True:
        folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed).split(
            dev_idx, y_all[dev_idx], groups[dev_idx]))
        for f, (tr_l, cv_l) in enumerate(folds, 1):
            tag = f"{cname}_s{seed}_f{f:02d}"
            cache = OUT / "folds" / f"{tag}.npz"
            fit_all, cv_idx = dev_idx[tr_l], dev_idx[cv_l]
            assert not (set(groups[fit_all]) & set(groups[cv_idx])), "group leakage inside CV"
            inner = list(StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=seed + f).split(
                fit_all, y_all[fit_all], groups[fit_all]))[0]
            fit_idx, sel_idx = fit_all[inner[0]], fit_all[inner[1]]
            do_cam = cname == "crx_ls05" and seed in GRADCAM_SEEDS
            cam_file = OUT / "folds" / f"{tag}_cam.npz"
            if cache.exists() and (not do_cam or cam_file.exists()):
                print("cached", tag)
                continue
            if time.time() - T0 > TIME_BUDGET_S - FOLD_MARGIN_S:
                print(f"TIME BUDGET reached before {tag}; skipping the remaining jobs", flush=True)
                OUT_OF_TIME = True
                break
            t1 = time.time()
            model, hist, best_ep, last_ep = train_model(cfg["arch"], fit_idx, sel_idx, cv_idx, seed, cfg["ls"])
            cv_lg, sel_lg, te_lg = (predict_logits(model, cv_idx), predict_logits(model, sel_idx),
                                    predict_logits(model, test_idx))
            np.savez_compressed(cache, cv_idx=cv_idx, cv_logits=cv_lg, sel_idx=sel_idx, sel_logits=sel_lg,
                                test_idx=test_idx, test_logits=te_lg, best_epoch=best_ep, epochs=last_ep,
                                n_fit=len(fit_idx))
            hist.to_csv(OUT / "folds" / f"{tag}_history.csv", index=False)
            if do_cam:
                rng = np.random.default_rng(seed * 100 + f)
                pick = np.concatenate([rng.choice(cv_idx[y_all[cv_idx] == k],
                                                  min(GC_PER_CLASS_PER_FOLD, int((y_all[cv_idx] == k).sum())),
                                                  replace=False) for k in range(K)])
                tbl, cams, curves = analyze_cam(model, pick, rng)
                tbl["fold"], tbl["seed"] = f, seed
                tbl.to_csv(OUT / "folds" / f"{tag}_cam_table.csv", index=False)
                np.savez_compressed(cam_file, idx=pick, cams=cams)
                pd.to_pickle(curves, OUT / "folds" / f"{tag}_curves.pkl")
            acc = accuracy_score(y_all[cv_idx], cv_lg.argmax(1))
            f1 = f1_score(y_all[cv_idx], cv_lg.argmax(1), average="macro", zero_division=0)
            print(f"{tag}: acc={acc:.4f} f1={f1:.4f} best_ep={best_ep}/{last_ep} {time.time()-t1:.0f}s "
                  f"| total {time.time()-T0:.0f}s", flush=True)
            del model
            if USE_CUDA:
                torch.cuda.empty_cache()

# %% [markdown]
# ## 5. Assemble OOF predictions, calibration and statistics

# %% [code]
def load_config_seed(cname, seed):
    z = [np.load(OUT / "folds" / f"{cname}_s{seed}_f{f:02d}.npz") for f in range(1, N_FOLDS + 1)]
    pos = {int(i): j for j, i in enumerate(dev_idx)}
    lg = np.zeros((len(dev_idx), K), np.float32)
    lg_cal = np.zeros_like(lg)
    fold_of = np.zeros(len(dev_idx), int)
    temps, test_probs_raw, test_probs_cal, test_logp_cal, fold_rows = [], [], [], [], []
    for f, d in enumerate(z, 1):
        T = fit_temperature(d["sel_logits"], y_all[d["sel_idx"]])    # temperature from the inner split only
        temps.append(T)
        rows = np.array([pos[int(i)] for i in d["cv_idx"]])
        lg[rows], fold_of[rows] = d["cv_logits"], f
        lg_cal[rows] = d["cv_logits"] / T
        test_probs_raw.append(softmax(d["test_logits"]))
        test_probs_cal.append(softmax(d["test_logits"], T))
        test_logp_cal.append(np.log(np.clip(softmax(d["test_logits"], T), 1e-12, 1)))
        yc = y_all[d["cv_idx"]]
        fold_rows.append(dict(config=cname, seed=seed, fold=f, n_cv=len(yc), n_fit=int(d["n_fit"]),
                              best_epoch=int(d["best_epoch"]), epochs=int(d["epochs"]), T=T,
                              cv_acc=float((d["cv_logits"].argmax(1) == yc).mean()),
                              cv_f1=float(f1_score(yc, d["cv_logits"].argmax(1), average="macro", zero_division=0)),
                              test_acc=float((d["test_logits"].argmax(1) == y_all[test_idx]).mean())))
    return dict(logits=lg, logits_cal=lg_cal, fold_of=fold_of, temps=temps, folds=pd.DataFrame(fold_rows),
                test_raw=np.mean(test_probs_raw, 0), test_cal=np.mean(test_probs_cal, 0),
                # geometric-mean ensemble: averaging probabilities softens an ensemble of calibrated members
                # (members disagree), so the ensemble ends up under-confident; averaging log-probabilities keeps
                # the calibrated sharpness
                test_cal_logavg=softmax(np.mean(test_logp_cal, 0)))


y_dev, g_dev, y_test, g_test = y_all[dev_idx], groups[dev_idx], y_all[test_idx], groups[test_idx]
R = {}
for cname, cfg in CONFIGS.items():
    for seed in cfg["seeds"]:
        if all((OUT / "folds" / f"{cname}_s{seed}_f{f:02d}.npz").exists() for f in range(1, N_FOLDS + 1)):
            R[(cname, seed)] = load_config_seed(cname, seed)
        else:
            print(f"SKIPPED incomplete config {cname} seed {seed} (not all folds finished)")
assert ("crx_ls05", 42) in R, "the main configuration (seed 42) did not finish"

summary_rows, fold_tables = [], []
for (cname, seed), r in R.items():
    p_raw, p_cal = softmax(r["logits"]), softmax(r["logits_cal"])
    mr, mc = prob_metrics(y_dev, p_raw), prob_metrics(y_dev, p_cal)
    tr, tc = prob_metrics(y_test, r["test_raw"]), prob_metrics(y_test, r["test_cal"])
    tl = prob_metrics(y_test, r["test_cal_logavg"])
    summary_rows += [dict(config=cname, seed=seed, split="OOF", calibration="raw", **mr),
                     dict(config=cname, seed=seed, split="OOF", calibration="temp_inner", **mc),
                     dict(config=cname, seed=seed, split="test_ensemble", calibration="raw", **tr),
                     dict(config=cname, seed=seed, split="test_ensemble", calibration="temp_inner", **tc),
                     dict(config=cname, seed=seed, split="test_ensemble", calibration="temp_logavg", **tl)]
    fold_tables.append(r["folds"])
summary = pd.DataFrame(summary_rows)
folds_df = pd.concat(fold_tables)
summary.to_csv(OUT / "tables" / "metrics_summary.csv", index=False)
folds_df.to_csv(OUT / "tables" / "fold_metrics.csv", index=False)
print(summary[["config", "seed", "split", "calibration", "accuracy", "macro_f1", "macro_auc",
               "ece", "brier"]].round(4).to_string(index=False))

# %% [code]
stats_out = {"n_dev": int(len(dev_idx)), "n_test": int(len(test_idx)), "n_boot": N_BOOT}
main = R[("crx_ls05", 42)]
p_main_raw, p_main_cal = softmax(main["logits"]), softmax(main["logits_cal"])

# (a) group-bootstrap CIs for the main model (seed 42), raw and calibrated
fns = {"accuracy": lambda y, p: float((p.argmax(1) == y).mean()),
       "macro_f1": lambda y, p: float(f1_score(y, p.argmax(1), average="macro", zero_division=0)),
       "macro_auc": macro_auc,
       "ece": lambda y, p: ece_equal_width(p.max(1), (p.argmax(1) == y).astype(float))[0],
       "brier": lambda y, p: float(((p - np.eye(K)[y]) ** 2).sum(1).mean())}
ci_rows = []
for tag, p in (("raw", p_main_raw), ("temp_inner", p_main_cal)):
    for m, fn in fns.items():
        ci, _ = group_bootstrap(fn, y_dev, p, g_dev, seed=1)
        ci_rows.append(dict(model="crx_ls05_s42", calibration=tag, metric=m, estimate=fn(y_dev, p),
                            group_boot_lo=ci[0], group_boot_hi=ci[1]))
pd.DataFrame(ci_rows).to_csv(OUT / "tables" / "group_bootstrap_ci.csv", index=False)
stats_out["group_bootstrap"] = ci_rows

# (b) fold-level intervals: naive t and Nadeau-Bengio corrected
fd = main["folds"]
n_tr, n_te = int(fd.n_fit.mean() + 0), int(fd.n_cv.mean())
n_train_full = int(len(dev_idx) * (N_FOLDS - 1) / N_FOLDS)
for m in ("cv_acc", "cv_f1"):
    s = fd[m].values
    stats_out[f"fold_{m}"] = {"mean": float(s.mean()), "sd": float(s.std(ddof=1)),
                              "naive_t_ci": [float(s.mean() - stats.t.ppf(.975, len(s) - 1) * s.std(ddof=1) / math.sqrt(len(s))),
                                             float(s.mean() + stats.t.ppf(.975, len(s) - 1) * s.std(ddof=1) / math.sqrt(len(s)))],
                              "nadeau_bengio_ci": corrected_fold_ci(s, n_train_full, int(fd.n_cv.mean()))}

# (c) seed-to-seed spread of the main configuration
seed_stats = {}
for split, cals in (("OOF", ("raw", "temp_inner")), ("test_ensemble", ("raw", "temp_inner", "temp_logavg"))):
    for cal in cals:
        sub = summary[(summary.config == "crx_ls05") & (summary.calibration == cal) & (summary.split == split)]
        for m in ("accuracy", "macro_f1", "macro_auc", "ece", "brier"):
            v = sub[m].values
            seed_stats[f"{split}_{cal}_{m}"] = {"values": v.tolist(), "mean": float(v.mean()),
                                                "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
stats_out["seed_spread"] = seed_stats

# (d) test-set ensemble (seed 42): Wilson + group-bootstrap
te_p = main["test_cal"]
k_ok = int((te_p.argmax(1) == y_test).sum())
ci_te, _ = group_bootstrap(fns["macro_f1"], y_test, te_p, g_test, seed=2)
stats_out["test_ensemble_s42"] = {"accuracy": k_ok / len(y_test), "wilson": wilson(k_ok, len(y_test)),
                                  "macro_f1": fns["macro_f1"](y_test, te_p), "macro_f1_group_boot": ci_te}
te_l = main["test_cal_logavg"]
ece_ci_prob, _ = group_bootstrap(fns["ece"], y_test, te_p, g_test, seed=3)
ece_ci_log, _ = group_bootstrap(fns["ece"], y_test, te_l, g_test, seed=3)
stats_out["test_ensemble_calibration_s42"] = {
    "prob_avg": {"ece": fns["ece"](y_test, te_p), "ci": ece_ci_prob},
    "logit_avg": {"ece": fns["ece"](y_test, te_l), "ci": ece_ci_log}}

# (e) paired comparisons on identical OOF images and folds (seed 42)
def paired(a, b, label):
    ca = (softmax(R[a]["logits"]).argmax(1) == y_dev)
    cb = (softmax(R[b]["logits"]).argmax(1) == y_dev)
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    mc = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    pa, pb = softmax(R[a]["logits"]), softmax(R[b]["logits"])
    ug, inv = np.unique(g_dev, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    rng, deltas = np.random.default_rng(3), []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        deltas.append(f1_score(y_dev[idx], pa[idx].argmax(1), average="macro", zero_division=0)
                      - f1_score(y_dev[idx], pb[idx].argmax(1), average="macro", zero_division=0))
    fa, fb = R[a]["folds"].cv_f1.values, R[b]["folds"].cv_f1.values
    try:
        w = stats.wilcoxon(fa, fb).pvalue
    except ValueError:
        w = None
    return {"comparison": label, "a_only_correct": n10, "b_only_correct": n01, "mcnemar_exact_p": float(mc),
            "delta_macro_f1": float(f1_score(y_dev, pa.argmax(1), average="macro") - f1_score(y_dev, pb.argmax(1), average="macro")),
            "delta_macro_f1_group_boot_ci": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            "fold_wilcoxon_p": None if w is None else float(w)}

stats_out["paired"] = []
if RUN_BASELINE and ("resnet18", 42) in R:
    stats_out["paired"].append(paired(("crx_ls05", 42), ("resnet18", 42), "SmootherCRXNet vs ResNet-18 (OOF)"))
if RUN_LS_ABLATION and ("crx_ls00", 42) in R:
    stats_out["paired"].append(paired(("crx_ls05", 42), ("crx_ls00", 42), "label smoothing 0.05 vs 0 (OOF)"))
    ece_d = []
    a_p, b_p = softmax(R[("crx_ls05", 42)]["logits"]), softmax(R[("crx_ls00", 42)]["logits"])
    ug, inv = np.unique(g_dev, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    rng = np.random.default_rng(4)
    for _ in range(N_BOOT):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        ea = ece_equal_width(a_p[idx].max(1), (a_p[idx].argmax(1) == y_dev[idx]).astype(float))[0]
        eb = ece_equal_width(b_p[idx].max(1), (b_p[idx].argmax(1) == y_dev[idx]).astype(float))[0]
        ece_d.append(ea - eb)
    stats_out["label_smoothing_ece_delta"] = {"delta_ece_ls05_minus_ls00": float(np.mean(ece_d)),
                                                "ci": [float(np.percentile(ece_d, 2.5)), float(np.percentile(ece_d, 97.5))]}

# (f) per-class group-bootstrap CI of F1 and Wilson CI of recall (main model, calibrated = same argmax)
pred_m = p_main_cal.argmax(1)
cls_rows = []
for k in range(K):
    f1k = lambda y, p, k=k: float(f1_score((y == k).astype(int), (p.argmax(1) == k).astype(int), zero_division=0))
    ci, _ = group_bootstrap(f1k, y_dev, p_main_cal, g_dev, seed=5)
    sup = int((y_dev == k).sum()); tp = int(((pred_m == k) & (y_dev == k)).sum())
    cls_rows.append(dict(cls=k, support=sup, recall=tp / sup, recall_wilson_lo=wilson(tp, sup)[0],
                         recall_wilson_hi=wilson(tp, sup)[1], f1=f1k(y_dev, p_main_cal),
                         f1_group_boot_lo=ci[0], f1_group_boot_hi=ci[1],
                         classwise_ece=classwise_ece(p_main_cal, y_dev)[1][k]))
pd.DataFrame(cls_rows).to_csv(OUT / "tables" / "per_class.csv", index=False)
stats_out["per_class"] = cls_rows
stats_out["duplicate_audit"] = dup_report
stats_out["temperatures_main_s42"] = main["temps"]
(OUT / "stats.json").write_text(json.dumps(stats_out, indent=2, default=float))
print(json.dumps({k: v for k, v in stats_out.items() if k not in ("per_class", "group_bootstrap")}, indent=2, default=float)[:6000])

# %% [markdown]
# ## 6. Grad-CAM quantification and figures

# %% [code]
cam_tbl = pd.concat([pd.read_csv(p) for p in sorted((OUT / "folds").glob("crx_ls05_s*_f*_cam_table.csv"))]) \
    if list((OUT / "folds").glob("crx_ls05_s*_f*_cam_table.csv")) else pd.DataFrame()
gc_stats = {}
if len(cam_tbl):
    cam_tbl.to_csv(OUT / "tables" / "gradcam_image_table.csv", index=False)
    area = {"border10": 1 - (1 - 2 * max(1, int(0.10 * IMAGE_SIZE)) / IMAGE_SIZE) ** 2,
            "top20": int(0.20 * IMAGE_SIZE) / IMAGE_SIZE,
            "center": (int(0.85 * IMAGE_SIZE) - int(0.20 * IMAGE_SIZE)) * (int(0.80 * IMAGE_SIZE) - int(0.20 * IMAGE_SIZE)) / IMAGE_SIZE ** 2}
    for reg, a in area.items():
        ratio = cam_tbl[f"mass_{reg}"] / a                         # >1: more CAM mass than the region's area share
        gc_stats[f"overattention_{reg}"] = {"area_share": float(a), "mean_mass": float(cam_tbl[f"mass_{reg}"].mean()),
                                            "mean_ratio": float(ratio.mean()), "median_ratio": float(ratio.median()),
                                            "frac_images_ratio_gt1": float((ratio > 1).mean())}
    base_acc = float((cam_tbl.label == cam_tbl.pred).mean())
    gc_stats["n_images"] = int(len(cam_tbl)); gc_stats["accuracy_unoccluded"] = base_acc
    for occ in ("occl_cam15", "occl_rand15", "occl_border10", "occl_top20", "occl_center"):
        gc_stats[occ] = {"accuracy": float(cam_tbl[occ].mean()),
                         "accuracy_drop": base_acc - float(cam_tbl[occ].mean()),
                         "mean_p_true": float(cam_tbl[occ + "_ptrue"].mean())}
    # paired sign test: does removing CAM-top cells hurt more than removing random cells?
    b_ = int(((cam_tbl.occl_cam15 == 0) & (cam_tbl.occl_rand15 == 1)).sum())
    c_ = int(((cam_tbl.occl_cam15 == 1) & (cam_tbl.occl_rand15 == 0)).sum())
    gc_stats["cam15_vs_rand15_discordant"] = {"cam_wrong_rand_right": b_, "cam_right_rand_wrong": c_,
                                              "exact_p": float(stats.binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0}
    curves = []
    for p_ in sorted((OUT / "folds").glob("crx_ls05_s*_f*_curves.pkl")):
        curves += pd.read_pickle(p_)
    if curves:
        agg = {k: np.mean([c[k] for c in curves], 0) for k in curves[0]}
        trap = getattr(np, "trapezoid", None) or np.trapz
        gc_stats["curves"] = {k: v.tolist() for k, v in agg.items()}
        gc_stats["auc"] = {k: float(trap(v, FRACS)) for k, v in agg.items()}
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
        for k, c, ls_ in (("cam", "#d62728", "-"), ("rand", "#7f7f7f", "--")):
            ax[0].plot(FRACS * 100, agg[f"del_{k}"], color=c, ls=ls_, label=f"{k} order (AUC {gc_stats['auc'][f'del_{k}']:.3f})")
            ax[1].plot(FRACS * 100, agg[f"ins_{k}"], color=c, ls=ls_, label=f"{k} order (AUC {gc_stats['auc'][f'ins_{k}']:.3f})")
        ax[0].set(title="Deletion (lower AUC = more faithful)", xlabel="% cells removed", ylabel="p(predicted class)")
        ax[1].set(title="Insertion (higher AUC = more faithful)", xlabel="% cells inserted")
        ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
        fig.savefig(OUT / "figures" / "gradcam_deletion_insertion.png", dpi=300)
        plt.close(fig)
    # over-attention ratios per class
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for a_, reg in zip(ax, ("border10", "top20")):
        data = [(cam_tbl[cam_tbl.label == k][f"mass_{reg}"] / area[reg]).values for k in range(K)]
        a_.boxplot(data, showfliers=False)
        a_.set_xticks(range(1, K + 1)); a_.set_xticklabels([f"{k:02d}" for k in range(K)])
        a_.axhline(1.0, color="r", ls="--", lw=1)
        a_.set(title=f"CAM mass / area share: {reg}", xlabel="class", ylabel="ratio (1 = uniform)")
    fig.savefig(OUT / "figures" / "gradcam_overattention.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 2.8), constrained_layout=True)
    names = ["occl_cam15", "occl_rand15", "occl_border10", "occl_top20", "occl_center"]
    ax.bar(range(len(names)), [gc_stats[n]["accuracy"] for n in names], color=["#d62728", "#7f7f7f", "#1f77b4", "#1f77b4", "#1f77b4"])
    ax.axhline(base_acc, color="k", ls="--", lw=1, label="no occlusion")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["CAM-top\n15%", "random\n15%", "border\n10%", "top\n20%", "centre"], fontsize=7)
    ax.set(ylabel="accuracy on OOF images", ylim=(0, 1.02)); ax.legend(fontsize=7)
    fig.savefig(OUT / "figures" / "gradcam_occlusion.png", dpi=300)
    plt.close(fig)
    # random sample grid (3 per class), each explained by the model that did not train on it
    rng = np.random.default_rng(7)
    sel = []
    for k in range(K):
        sub = cam_tbl[cam_tbl.label == k]
        sel += sub.iloc[rng.choice(len(sub), min(3, len(sub)), replace=False)].to_dict("records")
    cam_store = {}
    for p_ in sorted((OUT / "folds").glob("crx_ls05_s*_f*_cam.npz")):
        z = np.load(p_)
        tag = p_.name.split("_cam")[0]
        for i, c in zip(z["idx"], z["cams"]):
            cam_store[(tag, int(i))] = c
    fig, axes = plt.subplots(K, 3, figsize=(7.2, 2.2 * K), constrained_layout=True)
    for r_i, rec in enumerate(sel):
        tag = f"crx_ls05_s{int(rec['seed'])}_f{int(rec['fold']):02d}"
        c = cam_store.get((tag, int(rec["idx"])))
        a_ = axes.ravel()[r_i]
        a_.imshow(X_u8[int(rec["idx"])], cmap="gray")
        if c is not None:
            a_.imshow(c.astype(np.float32), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        a_.set_title(f"true {int(rec['label']):02d} / pred {int(rec['pred']):02d}  p={rec['p_pred']:.2f}", fontsize=7)
        a_.axis("off")
    fig.savefig(OUT / "figures" / "gradcam_random_oof_grid.png", dpi=200)
    plt.close(fig)
(OUT / "gradcam_stats.json").write_text(json.dumps(gc_stats, indent=2, default=float))
print(json.dumps({k: v for k, v in gc_stats.items() if k != "curves"}, indent=2, default=float)[:5000])

# %% [code]
# ---- calibration, learning-curve, confusion and fold figures ----------------
def reliability_points(conf, correct, n_bins=15, mass=True):
    if mass:
        parts = np.array_split(np.argsort(conf), n_bins)
        return np.array([[conf[p].mean(), correct[p].mean()] for p in parts if len(p)])
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            out.append([conf[m].mean(), correct[m].mean()])
    return np.array(out)


fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
for lab, p, c in (("raw", p_main_raw, "#1f77b4"), ("temp. (inner split)", p_main_cal, "#ff7f0e")):
    pts = reliability_points(p.max(1), (p.argmax(1) == y_dev).astype(float))
    ece_v = ece_equal_width(p.max(1), (p.argmax(1) == y_dev).astype(float))[0]
    ax[0].plot(pts[:, 0], pts[:, 1], "o-", color=c, ms=3, label=f"{lab} (ECE {ece_v:.4f})")
ax[0].set(xlabel="mean confidence (equal-mass bins)", ylabel="accuracy", title="Reliability, main model s42"); ax[0].legend(fontsize=7)
if RUN_LS_ABLATION and ("crx_ls00", 42) in R:
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    for lab, key, c in (("LS 0.05", ("crx_ls05", 42), "#1f77b4"), ("LS 0.00", ("crx_ls00", 42), "#2ca02c")):
        p = softmax(R[key]["logits"])
        pts = reliability_points(p.max(1), (p.argmax(1) == y_dev).astype(float))
        e = ece_equal_width(p.max(1), (p.argmax(1) == y_dev).astype(float))[0]
        ax[1].plot(pts[:, 0], pts[:, 1], "o-", color=c, ms=3, label=f"{lab} (ECE {e:.4f})")
    ax[1].set(xlabel="mean confidence", ylabel="accuracy", title="Label-smoothing ablation (raw)"); ax[1].legend(fontsize=7)
ax[2].hist(p_main_raw.max(1), bins=30, range=(0, 1), alpha=0.7, label="raw")
ax[2].hist(p_main_cal.max(1), bins=30, range=(0, 1), alpha=0.7, label="calibrated")
ax[2].set(yscale="log", xlabel="max probability", ylabel="images", title="Confidence histogram"); ax[2].legend(fontsize=7)
fig.savefig(OUT / "figures" / "calibration.png", dpi=300)
plt.close(fig)

hist = pd.concat([pd.read_csv(OUT / "folds" / f"crx_ls05_s42_f{f:02d}_history.csv").assign(fold=f) for f in range(1, N_FOLDS + 1)])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
g = hist.groupby("epoch")
for a_, (tr, mo, yl) in zip(ax, (("train_loss", "mon_loss", "loss"), ("train_acc", "mon_acc", "accuracy"))):
    for col, lab, c in ((tr, "train", "#1f77b4"), (mo, "CV fold (monitor)", "#ff7f0e")):
        m, s = g[col].mean(), g[col].std(ddof=1).fillna(0)
        a_.plot(m.index, m.values, color=c, label=lab); a_.fill_between(m.index, m - s, m + s, color=c, alpha=0.15)
    a_.set(xlabel="epoch", ylabel=yl); a_.legend(fontsize=7)
fig.savefig(OUT / "figures" / "learning_curves.png", dpi=300)
plt.close(fig)

cm = confusion_matrix(y_dev, p_main_cal.argmax(1), labels=range(K))
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.6, 3.2), constrained_layout=True)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(K):
    for j in range(K):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > .5 else "black")
ax.set(xticks=range(K), yticks=range(K), xlabel="predicted", ylabel="ground truth"); ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046)
fig.savefig(OUT / "figures" / "oof_confusion.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(4.4, 2.8), constrained_layout=True)
for j, (cname, seed) in enumerate(R):
    v = R[(cname, seed)]["folds"].cv_f1.values
    ax.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-.12, .12, len(v)), v, s=14)
ax.set_xticks(range(len(R))); ax.set_xticklabels([f"{c}\ns{s}" for c, s in R], fontsize=6)
ax.set(ylabel="fold macro-F1")
fig.savefig(OUT / "figures" / "fold_scores_by_config.png", dpi=300)
plt.close(fig)

# ---- local-MLflow ingest file (no tracking server is reachable from Kaggle) ----
mlflow_payload = {
    "experiment": RUN_NAME,
    "params": {"epochs": EPOCHS, "folds": N_FOLDS, "seeds": list(MAIN_SEEDS), "patience": PATIENCE,
               "group_hamming": GROUP_HAMMING, "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE},
    "metrics": {f"{r.config}_s{r.seed}_{r.split}_{r.calibration}_{m}": float(getattr(r, m))
                for r in summary.itertuples() for m in ("accuracy", "macro_f1", "macro_auc", "ece", "brier")},
}
(OUT / "mlflow_ingest.json").write_text(json.dumps(mlflow_payload, indent=2))
print(f"DONE in {(time.time()-T0)/60:.1f} min; outputs in {OUT}")
