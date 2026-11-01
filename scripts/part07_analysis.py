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
