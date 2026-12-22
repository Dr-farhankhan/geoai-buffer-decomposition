"""
14_per_patch_errors_A2.py
=========================
Reviewer comment 5 (and supports comments 1, 3, 6).

STAGE 1  Inference (needs GPU or CPU + torch + segmentation_models_pytorch)
    Re-runs the 15 saved seed-42 checkpoints (5 folds x schemes A/B/C) on
      - their own Nagpur validation patches, and
      - all 886 Wardha patches,
    and stores a 5x5 confusion matrix for EVERY patch. Nothing is retrained.
    The patch confusions are summed and checked against the mIoU already in
    08_model_training/step8_all_run_metrics.csv (seed 42) to prove that the
    checkpoints and preprocessing are reproduced exactly.

STAGE 2  Analysis (numpy/pandas only)
    (a) Out-of-fold error map: every Nagpur patch is predicted once by the
        Scheme B model of its fold (and once by Scheme C). The empirical
        semivariogram of these per-patch prediction errors gives the range of
        spatial dependence in PREDICTION ERRORS, which the reviewer asked for,
        to set beside the 13-21 km spectral ranges.
    (b) Boundary test (paired, same validation patch under B and C):
        C_error - B_error as a function of the patch's edge distance to the
        nearest Scheme B training patch. If residual short-range dependence
        explains the B-C internal difference, B's advantage should be
        concentrated near the fold boundary and vanish in the fold interior.
        A uniform difference points instead to training-set representativeness.
    (c) Error vs distance to nearest training patch for B models (descriptive).
    (d) Per-patch Wardha errors for B and C, strict/proximal, and versus
        distance to Nagpur (supports comment 6).

Usage (Anaconda Prompt, the same environment used for 08_train_primary_models.py):
    cd /d "<PROJECT_DIR>"
    python 14_per_patch_errors_A2.py "<PROJECT_DIR>"

Re-running skips models already processed. Use  --analysis-only  to rerun Stage 2.
Writes to  <root>\\14_per_patch_errors\\  and changes nothing else.
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import sys
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = Path(ARGS[0] if ARGS else PROJECT_DIR)
ANALYSIS_ONLY = "--analysis-only" in sys.argv
OUT = ROOT / "14_per_patch_errors"
PATCH_DIR = OUT / "per_patch"
OUT.mkdir(exist_ok=True)
PATCH_DIR.mkdir(exist_ok=True)

NUM_CLASSES = 5
IGNORE_INDEX = 255
CLASS_NAMES = ["Tree_cover", "Cropland", "Built_up", "Open_land", "Permanent_water"]
SCHEMES = ["A_random", "B_spatial", "C_buffered"]
SEED = 42
BATCH_SIZE = 8
N_BOOT = 5000
RNG = np.random.default_rng(20261213)

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


# ==========================================================================
# STAGE 1  inference
# ==========================================================================
def run_inference():
    import torch
    import segmentation_models_pytorch as smp

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    log(f"Device: {device}")

    manifest = pd.read_csv(ROOT / "05_final_splits" / "step5_primary_split_manifest.csv")
    wardha = pd.read_csv(ROOT / "06_wardha_benchmark" / "step6_wardha_full_manifest.csv")

    def load_patch(img_path, mask_path):
        image = np.load(img_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.int64)
        ignore = mask == IGNORE_INDEX
        if ignore.any():
            image[:, ignore] = 0.0          # identical to training preprocessing
        return image, mask

    @torch.no_grad()
    def predict_confusions(model, table):
        """Return (n_patches, 5, 5) confusion array; rows=reference, cols=predicted."""
        out = np.zeros((len(table), NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        rows = table.reset_index(drop=True)
        for start in range(0, len(rows), BATCH_SIZE):
            chunk = rows.iloc[start:start + BATCH_SIZE]
            imgs, masks = zip(*(load_patch(r.image_path, r.mask_path) for r in chunk.itertuples()))
            x = torch.from_numpy(np.stack(imgs)).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            for j, m in enumerate(masks):
                v = m != IGNORE_INDEX
                enc = m[v] * NUM_CLASSES + pred[j][v]
                out[start + j] = np.bincount(enc, minlength=NUM_CLASSES ** 2).reshape(
                    NUM_CLASSES, NUM_CLASSES)
        return out

    def find_ckpt(exp, scheme):
        pat = str(ROOT / "08_model_training" / "checkpoints" /
                  f"exp{exp:02d}_{scheme}_seed{SEED}_final.pth")
        hits = glob.glob(pat) or [p for p in glob.glob(str(ROOT / "08_model_training" /
                                  "checkpoints" / "*.pth"))
                                  if Path(p).name.lower() == Path(pat).name.lower()]
        return hits[0] if hits else None

    for exp in range(1, 6):
        for scheme in SCHEMES:
            tag = f"exp{exp:02d}_{scheme}_seed{SEED}"
            done = PATCH_DIR / f"{tag}_patch_confusions.npz"
            if done.exists():
                log(f"skip (done): {tag}")
                continue
            ck = find_ckpt(exp, scheme)
            if ck is None:
                log(f"MISSING checkpoint: {tag}")
                continue
            model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                             in_channels=6, classes=NUM_CLASSES)
            state = torch.load(ck, map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            model.to(device).eval()

            split = manifest[(manifest.experiment_id == exp) & (manifest.scheme == scheme)]
            val = split[split.role == "validation"].reset_index(drop=True)
            log(f"{tag}: {len(val)} validation + {len(wardha)} Wardha patches ...")
            cv = predict_confusions(model, val)
            cw = predict_confusions(model, wardha)
            np.savez_compressed(done, val_patch_id=val.patch_id.to_numpy(), val_conf=cv,
                                wardha_patch_id=wardha.patch_id.to_numpy(), wardha_conf=cw)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ==========================================================================
# metrics helpers
# ==========================================================================
def miou_from_conf(c):
    inter = np.diag(c).astype(float)
    union = c.sum(0) + c.sum(1) - inter
    iou = np.divide(inter, union, out=np.full(NUM_CLASSES, np.nan), where=union > 0)
    return np.nanmean(iou), iou


def patch_table(ids, conf):
    valid = conf.sum((1, 2))
    correct = np.trace(conf, axis1=1, axis2=2)
    err = 1 - correct / np.maximum(valid, 1)
    pm = np.array([miou_from_conf(c)[0] for c in conf])
    return pd.DataFrame({"patch_id": ids, "valid_pixels": valid,
                         "pixel_error": err, "patch_miou": pm})


def rect_edge_dist(a, b):
    """Min edge-to-edge distance (km) from each rectangle in a to any rectangle in b.
    a, b: arrays [left, bottom, right, top] in metres (axis-aligned patches)."""
    out = np.empty(len(a))
    for i0 in range(0, len(a), 256):
        A = a[i0:i0 + 256, None, :]
        dx = np.maximum(0, np.maximum(b[None, :, 0] - A[..., 2], A[..., 0] - b[None, :, 2]))
        dy = np.maximum(0, np.maximum(b[None, :, 1] - A[..., 3], A[..., 1] - b[None, :, 3]))
        out[i0:i0 + 256] = np.hypot(dx, dy).min(1) / 1000
    return out


def empirical_variogram(xy_m, z, max_lag_km=40, bin_km=2):
    d = np.sqrt(((xy_m[:, None, :] - xy_m[None, :, :]) ** 2).sum(-1)) / 1000
    iu = np.triu_indices(len(z), 1)
    d = d[iu]
    sq = 0.5 * (z[:, None] - z[None, :])[iu] ** 2
    edges = np.arange(0, max_lag_km + bin_km, bin_km)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d > lo) & (d <= hi)
        if m.sum() >= 30:
            rows.append({"lag_lo_km": lo, "lag_hi_km": hi, "lag_mean_km": d[m].mean(),
                         "n_pairs": int(m.sum()), "semivariance": sq[m].mean()})
    return pd.DataFrame(rows)


def fit_exponential(vg, sill_total):
    """gamma(h) = nugget + psill * (1 - exp(-3h/a)); a = effective range (km)."""
    h, g, w = vg.lag_mean_km.to_numpy(), vg.semivariance.to_numpy(), vg.n_pairs.to_numpy()
    best = None
    for a in np.linspace(0.5, 60, 600):
        X = np.column_stack([np.ones_like(h), 1 - np.exp(-3 * h / a)])
        W = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * W[:, None], g * W, rcond=None)
        if coef[0] < 0 or coef[1] < 0:
            continue
        sse = (w * (g - X @ coef) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, a, coef[0], coef[1])
    if best is None:
        return {"effective_range_km": np.nan}
    return {"effective_range_km": best[1], "nugget": best[2], "partial_sill": best[3],
            "nugget_ratio": best[2] / max(best[2] + best[3], 1e-12),
            "range_at_search_limit": bool(best[1] >= 59.9),
            "sample_variance": sill_total}


def boot_mean_ci(x, groups=None):
    """Bootstrap CI of the mean; if groups given, resample groups (folds)."""
    x = np.asarray(x, float)
    if groups is None:
        b = RNG.choice(x, size=(N_BOOT, len(x))).mean(1)
    else:
        g = np.asarray(groups)
        ug = np.unique(g)
        idx = {k: np.where(g == k)[0] for k in ug}
        b = np.empty(N_BOOT)
        for i in range(N_BOOT):
            pick = RNG.choice(ug, len(ug))
            b[i] = np.concatenate([x[idx[k]] for k in pick]).mean()
    return np.percentile(b, [2.5, 97.5])


# ==========================================================================
# STAGE 2  analysis
# ==========================================================================
def analysis():
    log("\n=== STAGE 2  Analysis ===")
    manifest = pd.read_csv(ROOT / "05_final_splits" / "step5_primary_split_manifest.csv")
    wmeta = pd.read_csv(ROOT / "06_wardha_benchmark" / "step6_wardha_full_manifest.csv")
    runs = pd.read_csv(ROOT / "08_model_training" / "step8_all_run_metrics.csv")

    recs, wrecs, check = [], [], []
    for exp in range(1, 6):
        for scheme in SCHEMES:
            f = PATCH_DIR / f"exp{exp:02d}_{scheme}_seed{SEED}_patch_confusions.npz"
            if not f.exists():
                log(f"missing per-patch file: {f.name}")
                continue
            z = np.load(f)
            t = patch_table(z["val_patch_id"], z["val_conf"])
            t["experiment_id"], t["scheme"] = exp, scheme
            recs.append(t)
            tw = patch_table(z["wardha_patch_id"], z["wardha_conf"])
            tw["experiment_id"], tw["scheme"] = exp, scheme
            wrecs.append(tw)

            # reproduction check against stored seed-42 metrics
            ref = runs[(runs.experiment_id == exp) & (runs.scheme == scheme) & (runs.seed == SEED)]
            strict_ids = set(wmeta.loc[wmeta.strict_ood.astype(str).str.lower() == "true", "patch_id"])
            ws = np.isin(z["wardha_patch_id"], list(strict_ids))
            for name, conf in [("Nagpur_internal_validation", z["val_conf"].sum(0)),
                               ("Wardha_full", z["wardha_conf"].sum(0)),
                               ("Wardha_strict_20km", z["wardha_conf"][ws].sum(0))]:
                m, _ = miou_from_conf(conf)
                r = ref[ref.evaluation == name]
                stored = float(r.miou.iloc[0]) if len(r) else np.nan
                check.append({"experiment_id": exp, "scheme": scheme, "evaluation": name,
                              "recomputed_miou": m, "stored_miou": stored,
                              "abs_diff": abs(m - stored)})
    if not recs:
        log("No per-patch results yet. Run Stage 1 first.")
        return
    chk = pd.DataFrame(check)
    chk.to_csv(OUT / "A2_reproduction_check.csv", index=False)
    log(f"Reproduction check: max |recomputed - stored| mIoU = {chk.abs_diff.max():.5f} "
        f"(should be < 0.002; tiny differences come from GPU mixed precision)")
    if chk.abs_diff.max() > 0.01:
        log("WARNING: checkpoints do not reproduce the stored metrics. Stop and check "
            "the checkpoint files / preprocessing before using these results.")

    val = pd.concat(recs, ignore_index=True)
    war = pd.concat(wrecs, ignore_index=True)
    val.to_csv(OUT / "A2_nagpur_validation_patch_errors.csv", index=False)
    war.to_csv(OUT / "A2_wardha_patch_errors.csv", index=False)

    # geometry
    geo_cols = ["patch_id", "left", "bottom", "right", "top", "center_x", "center_y"]
    ngeo = (manifest[geo_cols].drop_duplicates("patch_id").set_index("patch_id"))
    val = val.join(ngeo, on="patch_id")

    # distance of each validation patch to nearest TRAINING patch of its own model
    # and to nearest Scheme-B training patch (same for B and C validation sets)
    dists = []
    for exp in range(1, 6):
        for scheme in SCHEMES:
            tr = manifest[(manifest.experiment_id == exp) & (manifest.scheme == scheme) &
                          (manifest.role == "train")]
            v = val[(val.experiment_id == exp) & (val.scheme == scheme)]
            if v.empty:
                continue
            d_own = rect_edge_dist(v[["left", "bottom", "right", "top"]].to_numpy(float),
                                   tr[["left", "bottom", "right", "top"]].to_numpy(float))
            trB = manifest[(manifest.experiment_id == exp) & (manifest.scheme == "B_spatial") &
                           (manifest.role == "train")]
            d_B = rect_edge_dist(v[["left", "bottom", "right", "top"]].to_numpy(float),
                                 trB[["left", "bottom", "right", "top"]].to_numpy(float))
            dists.append(pd.DataFrame({"experiment_id": exp, "scheme": scheme,
                                       "patch_id": v.patch_id.to_numpy(),
                                       "dist_to_own_train_km": d_own,
                                       "dist_to_B_train_km": d_B}))
    val = val.merge(pd.concat(dists), on=["experiment_id", "scheme", "patch_id"], how="left")
    val.to_csv(OUT / "A2_nagpur_validation_patch_errors.csv", index=False)

    # ---------------- (a) error variogram of out-of-fold B and C errors
    log("\n(a) Spatial dependence of out-of-fold PREDICTION ERRORS (Nagpur)")
    vg_rows, fit_rows = [], []
    for scheme in ["B_spatial", "C_buffered"]:
        s = val[val.scheme == scheme].drop_duplicates("patch_id")
        if len(s) < 100:
            continue
        xy = s[["center_x", "center_y"]].to_numpy(float)
        for metric in ["pixel_error", "patch_miou"]:
            zv = s[metric].to_numpy(float)
            ok = np.isfinite(zv)
            vg = empirical_variogram(xy[ok], zv[ok])
            vg["scheme"], vg["metric"] = scheme, metric
            vg_rows.append(vg)
            fit = fit_exponential(vg, float(np.var(zv[ok])))
            fit.update({"scheme": scheme, "metric": metric, "n_patches": int(ok.sum())})
            fit_rows.append(fit)
            # also with within-fold mean removed (removes fold-level offsets)
            zc = zv - s.groupby("experiment_id")[metric].transform("mean").to_numpy()
            vg2 = empirical_variogram(xy[ok], zc[ok])
            vg2["scheme"], vg2["metric"] = scheme, metric + "_fold_centred"
            vg_rows.append(vg2)
            f2 = fit_exponential(vg2, float(np.var(zc[ok])))
            f2.update({"scheme": scheme, "metric": metric + "_fold_centred",
                       "n_patches": int(ok.sum())})
            fit_rows.append(f2)
    if vg_rows:
        pd.concat(vg_rows).to_csv(OUT / "A2_error_semivariograms.csv", index=False)
        fits = pd.DataFrame(fit_rows)
        fits.to_csv(OUT / "A2_error_variogram_fits.csv", index=False)
        log(fits[["scheme", "metric", "n_patches", "effective_range_km", "nugget_ratio",
                  "range_at_search_limit"]].round(3).to_string(index=False))

    # ---------------- (b) paired boundary test
    log("\n(b) Paired boundary test: same validation patch, C error minus B error, "
        "by distance to nearest Scheme-B training patch")
    B = val[val.scheme == "B_spatial"].set_index(["experiment_id", "patch_id"])
    C = val[val.scheme == "C_buffered"].set_index(["experiment_id", "patch_id"])
    pair = B[["pixel_error", "patch_miou", "dist_to_B_train_km", "valid_pixels"]].join(
        C[["pixel_error", "patch_miou"]], rsuffix="_C", how="inner").reset_index()
    pair["err_C_minus_B"] = pair.pixel_error_C - pair.pixel_error
    pair["miou_B_minus_C"] = pair.patch_miou - pair.patch_miou_C
    pair.to_csv(OUT / "A2_paired_B_C_patches.csv", index=False)
    bins = [-0.001, 0.001, 2.56, 5, 10, 15, 20, 1e9]
    labels = ["touching (0 km)", "0-2.56 km", "2.56-5 km", "5-10 km", "10-15 km",
              "15-20 km", ">20 km"]
    pair["dist_bin"] = pd.cut(pair.dist_to_B_train_km, bins=bins, labels=labels)
    rows = []
    for lab, g in pair.groupby("dist_bin", observed=True):
        if len(g) < 5:
            continue
        lo, hi = boot_mean_ci(g.err_C_minus_B.to_numpy())
        rows.append({"distance_to_B_training": lab, "n_patches": len(g),
                     "n_folds": g.experiment_id.nunique(),
                     "mean_error_B": g.pixel_error.mean(), "mean_error_C": g.pixel_error_C.mean(),
                     "mean_C_minus_B": g.err_C_minus_B.mean(), "ci95_low": lo, "ci95_high": hi})
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "A2_boundary_test_by_distance.csv", index=False)
    log(bt.round(4).to_string(index=False))
    near = pair.dist_to_B_train_km <= 5
    far = pair.dist_to_B_train_km > 10
    if near.sum() > 10 and far.sum() > 10:
        dd = pair.loc[near, "err_C_minus_B"].mean() - pair.loc[far, "err_C_minus_B"].mean()
        # fold-cluster bootstrap of the near-minus-far contrast
        b = []
        ex = pair.experiment_id.to_numpy()
        ue = np.unique(ex)
        for _ in range(N_BOOT):
            pick = RNG.choice(ue, len(ue))
            sub = pd.concat([pair[ex == k] for k in pick])
            n_ = sub.dist_to_B_train_km <= 5
            f_ = sub.dist_to_B_train_km > 10
            if n_.sum() and f_.sum():
                b.append(sub.loc[n_, "err_C_minus_B"].mean() - sub.loc[f_, "err_C_minus_B"].mean())
        lo, hi = np.percentile(b, [2.5, 97.5])
        rho = pair[["dist_to_B_train_km", "err_C_minus_B"]].rank().corr().iloc[0, 1]
        log(f"\nNear (<=5 km) minus far (>10 km) in C-B error: {dd:+.4f} "
            f"(fold-cluster bootstrap 95% CI {lo:+.4f} to {hi:+.4f}); "
            f"Spearman(distance, C-B) = {rho:+.3f}")
        log("Interpretation: a clearly positive near-minus-far value means the buffer "
            "costs accuracy mainly near the fold boundary (residual short-range dependence). "
            "A value near zero with an overall positive C-B means the cost is spread through "
            "the fold, consistent with reduced training representativeness.")
        (OUT / "A2_boundary_contrast.json").write_text(json.dumps(
            {"near_le_5km_minus_far_gt_10km": dd, "ci95": [lo, hi],
             "spearman_distance_vs_C_minus_B": rho,
             "overall_mean_C_minus_B": pair.err_C_minus_B.mean()}, indent=2))

    # ---------------- (c) B error vs distance to own training (descriptive)
    sB = val[val.scheme == "B_spatial"].copy()
    sB["dist_bin"] = pd.cut(sB.dist_to_own_train_km, bins=bins, labels=labels)
    decay = sB.groupby("dist_bin", observed=True).agg(
        n=("pixel_error", "size"), mean_pixel_error=("pixel_error", "mean"),
        mean_patch_miou=("patch_miou", "mean")).reset_index()
    decay.to_csv(OUT / "A2_B_error_vs_distance_to_training.csv", index=False)

    # ---------------- (d) Wardha per patch
    war = war.merge(wmeta[["patch_id", "distance_to_nagpur_km", "strict_ood"]], on="patch_id",
                    how="left")
    war.to_csv(OUT / "A2_wardha_patch_errors.csv", index=False)
    wb = war[war.scheme == "B_spatial"].set_index(["experiment_id", "patch_id"])
    wc = war[war.scheme == "C_buffered"].set_index(["experiment_id", "patch_id"])
    wp = wb[["pixel_error", "distance_to_nagpur_km"]].join(wc[["pixel_error"]], rsuffix="_C")
    wp["C_minus_B"] = wp.pixel_error_C - wp.pixel_error
    wp = wp.reset_index()
    wp["dist_bin"] = pd.cut(wp.distance_to_nagpur_km, [-1, 5, 10, 20, 30, 1e9],
                            labels=["0-5", "5-10", "10-20", "20-30", ">30"])
    wt = wp.groupby("dist_bin", observed=True).agg(
        n=("C_minus_B", "size"), mean_error_B=("pixel_error", "mean"),
        mean_error_C=("pixel_error_C", "mean"), mean_C_minus_B=("C_minus_B", "mean")).reset_index()
    wt.to_csv(OUT / "A2_wardha_B_vs_C_by_distance_to_nagpur.csv", index=False)
    log("\n(d) Wardha: B vs C per-patch pixel error by distance to Nagpur (km)")
    log(wt.round(4).to_string(index=False))

    # ---------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        if vg_rows:
            vgs = pd.concat(vg_rows)
            for (scheme, metric), g in vgs[vgs.metric == "pixel_error"].groupby(["scheme", "metric"]):
                axes[0].plot(g.lag_mean_km, g.semivariance, "o-", ms=3, label=scheme)
            axes[0].axvline(20, ls="--", c="k", lw=0.8)
            axes[0].set_xlabel("Lag (km)")
            axes[0].set_ylabel("Semivariance of patch pixel error")
            axes[0].set_title("(a) Out-of-fold error semivariogram")
            axes[0].legend(frameon=False)
        if len(bt):
            x = np.arange(len(bt))
            axes[1].errorbar(x, bt.mean_C_minus_B,
                             yerr=[bt.mean_C_minus_B - bt.ci95_low, bt.ci95_high - bt.mean_C_minus_B],
                             fmt="o", capsize=3)
            axes[1].axhline(0, c="k", lw=0.8)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(bt.distance_to_B_training, rotation=30, ha="right")
            axes[1].set_ylabel("Pixel error: C minus B")
            axes[1].set_title("(b) Paired B-C difference vs\ndistance to B training")
        fig.tight_layout()
        fig.savefig(OUT / "A2_error_dependence_figure.png", dpi=300)
        plt.close(fig)
    except Exception as ex:  # noqa: BLE001
        log(f"(figure skipped: {ex})")


def main():
    log(f"Project folder: {ROOT}")
    if not ANALYSIS_ONLY:
        run_inference()
        # Run Stage 2 in a fresh process without torch loaded. On Windows,
        # torch and numpy/MKL can each load libiomp5md.dll (OMP Error #15).
        import subprocess
        (OUT / "summary_A2_inference.txt").write_text("\n".join(LOG), encoding="utf-8")
        log("\nStarting Stage 2 in a separate process ...")
        rc = subprocess.call([sys.executable, __file__, str(ROOT), "--analysis-only"])
        if rc != 0:
            print("Stage 2 failed; run again with --analysis-only to see the error.")
        return
    analysis()
    (OUT / "summary_A2.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nOutputs in: {OUT}")


if __name__ == "__main__":
    main()
