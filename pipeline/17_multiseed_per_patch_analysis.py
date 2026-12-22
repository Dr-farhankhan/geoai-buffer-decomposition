"""
17_multiseed_per_patch_analysis.py
==================================
Run AFTER 16_train_extra_seeds_and_matched.py. Replaces 14 + 15 for the
paper: same analyses, now over ALL seeds with checkpoints and including
Scheme D (composition-matched buffered block).

STAGE 1  Inference: every available B, C, D checkpoint is run on its Nagpur
         validation fold and all 886 Wardha patches; a 5x5 confusion matrix is
         stored per patch (14_per_patch_errors\\per_patch\\, existing files
         reused). Each model's summed confusions are checked against the
         metrics stored when it was trained.
STAGE 2  (runs in a separate process to avoid the Windows OpenMP clash)
  R1  Run-level results recomputed from the checkpoints: internal and Wardha
      mIoU / class IoU for B, C, D; paired contrasts B-C, B-D, D-C with a
      hierarchical bootstrap (folds, then seeds within folds), and the share
      of the B-C drop removed by composition matching, (D-C)/(B-C).
  R2  mIoU and class IoU by distance band to the nearest Scheme-B training
      patch, for C vs B and D vs B (same patches, fold-cluster bootstrap).
  R3  Boundary contrast in pixel error (near <=5 km minus far >10 km).
  R4  Semivariogram of seed-averaged out-of-fold pixel error (B, C, D),
      raw and fold-centred, with exponential effective range.

Usage:
    python 17_multiseed_per_patch_analysis.py "<PROJECT_DIR>"
    add --analysis-only to skip inference.
Outputs: <root>\\17_multiseed_analysis\\
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import sys
import glob
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = Path(ARGS[0] if ARGS else PROJECT_DIR)
ANALYSIS_ONLY = "--analysis-only" in sys.argv
PATCH_DIR = ROOT / "14_per_patch_errors" / "per_patch"
OUT = ROOT / "17_multiseed_analysis"
PATCH_DIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

K = 5
IGNORE_INDEX = 255
CLASS_NAMES = ["Tree_cover", "Cropland", "Built_up", "Open_land", "Permanent_water"]
SCHEMES = ["B_spatial", "C_buffered", "D_matched", "E_composition"]
SHORT = {"B_spatial": "B", "C_buffered": "C", "D_matched": "D", "E_composition": "E"}
BATCH_SIZE = 8
N_BOOT = 3000
RNG = np.random.default_rng(20261213)
BANDS = [(-0.001, 0.001, "touching (0 km)"), (0.001, 5, "0-5 km"), (5, 10, "5-10 km"),
         (10, 20, "10-20 km"), (20, 1e9, ">20 km")]
CKPT_DIRS = [ROOT / "08_model_training" / "checkpoints", ROOT / "16_extra_training" / "checkpoints"]
METRIC_FILES = [ROOT / "08_model_training" / "step8_all_run_metrics.csv",
                ROOT / "16_extra_training" / "step16_all_run_metrics.csv"]
LOG = []


def log(m=""):
    print(m)
    LOG.append(str(m))


def manifests():
    m = pd.read_csv(ROOT / "05_final_splits" / "step5_primary_split_manifest.csv")
    d_path = ROOT / "16_extra_training" / "splits" / "step16_matched_split_manifest.csv"
    if d_path.exists():
        m = pd.concat([m, pd.read_csv(d_path)], ignore_index=True)
    e_path = ROOT / "16_extra_training" / "splits" / "step16_E_split_manifest.csv"
    if e_path.exists():
        m = pd.concat([m, pd.read_csv(e_path)], ignore_index=True)
    return m


def available_checkpoints():
    found = {}
    for d in CKPT_DIRS:
        for p in glob.glob(str(d / "*_final.pth")):
            name = Path(p).name
            for s in SCHEMES:
                if f"_{s.lower()}_" in name.lower():
                    exp = int(name[3:5])
                    seed = int(name.lower().split("_seed")[1].split("_")[0])
                    # prefer the most recent location (16_) if duplicated
                    found[(exp, s, seed)] = p
    return found


# ==========================================================================
# STAGE 1
# ==========================================================================
def run_inference():
    import torch
    import segmentation_models_pytorch as smp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    man = manifests()
    wardha = pd.read_csv(ROOT / "06_wardha_benchmark" / "step6_wardha_full_manifest.csv")
    ck = available_checkpoints()
    log(f"Device: {device}. Checkpoints found: {len(ck)} "
        f"({pd.Series([k[1] for k in ck]).value_counts().to_dict()})")

    def load(img, msk):
        image = np.load(img).astype(np.float32)
        mask = np.load(msk).astype(np.int64)
        ig = mask == IGNORE_INDEX
        if ig.any():
            image[:, ig] = 0.0
        return image, mask

    @torch.no_grad()
    def confs(model, table):
        out = np.zeros((len(table), K, K), dtype=np.int64)
        t = table.reset_index(drop=True)
        for s in range(0, len(t), BATCH_SIZE):
            ch = t.iloc[s:s + BATCH_SIZE]
            ims, mks = zip(*(load(r.image_path, r.mask_path) for r in ch.itertuples()))
            x = torch.from_numpy(np.stack(ims)).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                lg = model(x)
            pr = torch.argmax(lg, 1).cpu().numpy()
            for j, m in enumerate(mks):
                v = m != IGNORE_INDEX
                out[s + j] = np.bincount(m[v] * K + pr[j][v], minlength=K * K).reshape(K, K)
        return out

    for (exp, scheme, seed), path in sorted(ck.items()):
        f = PATCH_DIR / f"exp{exp:02d}_{scheme}_seed{seed}_patch_confusions.npz"
        if f.exists():
            continue
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=6, classes=K)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False)
                              ["model_state_dict"])
        model.to(device).eval()
        sp = man[(man.experiment_id == exp) & (man.scheme == scheme)]
        val = sp[sp.role == "validation"].reset_index(drop=True)
        log(f"inference: exp{exp:02d} {scheme} seed{seed}")
        np.savez_compressed(f, val_patch_id=val.patch_id.to_numpy(), val_conf=confs(model, val),
                            wardha_patch_id=wardha.patch_id.to_numpy(),
                            wardha_conf=confs(model, wardha))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ==========================================================================
# helpers
# ==========================================================================
def iou(c):
    inter = np.diag(c).astype(float)
    union = c.sum(0) + c.sum(1) - inter
    v = np.divide(inter, union, out=np.full(K, np.nan), where=union > 0)
    return np.nanmean(v), v


def rect_min_edge_km(a, b):
    out = np.empty(len(a))
    for i0 in range(0, len(a), 256):
        A = a[i0:i0 + 256, None, :]
        dx = np.maximum(0, np.maximum(b[None, :, 0] - A[..., 2], A[..., 0] - b[None, :, 2]))
        dy = np.maximum(0, np.maximum(b[None, :, 1] - A[..., 3], A[..., 1] - b[None, :, 3]))
        out[i0:i0 + 256] = np.hypot(dx, dy).min(1) / 1000
    return out


def hboot_runs(df, col):
    """df has fold, seed, col. Resample folds, then seeds within fold."""
    folds = sorted(df.fold.unique())
    by = {f: df[df.fold == f][col].to_numpy() for f in folds}
    b = np.empty(N_BOOT)
    for i in range(N_BOOT):
        vals = []
        for f in RNG.choice(folds, len(folds)):
            v = by[f]
            vals.append(RNG.choice(v, len(v)))
        b[i] = np.concatenate(vals).mean()
    return b


def variogram(xy, z, max_lag=40, step=2):
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) / 1000
    iu = np.triu_indices(len(z), 1)
    d, sq = d[iu], 0.5 * (z[:, None] - z[None])[iu] ** 2
    rows = []
    for lo in np.arange(0, max_lag, step):
        m = (d > lo) & (d <= lo + step)
        if m.sum() >= 30:
            rows.append({"lag_mean_km": d[m].mean(), "n_pairs": int(m.sum()),
                         "semivariance": sq[m].mean()})
    return pd.DataFrame(rows)


def fit_exp(vg):
    h, g, w = vg.lag_mean_km.to_numpy(), vg.semivariance.to_numpy(), vg.n_pairs.to_numpy()
    best = None
    for a in np.linspace(0.5, 60, 600):
        X = np.column_stack([np.ones_like(h), 1 - np.exp(-3 * h / a)])
        W = np.sqrt(w)
        c, *_ = np.linalg.lstsq(X * W[:, None], g * W, rcond=None)
        if c.min() < 0:
            continue
        sse = (w * (g - X @ c) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, a, c[0], c[1])
    if best is None:
        return {"effective_range_km": np.nan}
    return {"effective_range_km": best[1], "nugget_ratio": best[2] / (best[2] + best[3]),
            "at_search_limit": bool(best[1] >= 59.9)}


# ==========================================================================
# STAGE 2
# ==========================================================================
def analysis():
    man = manifests()
    wmeta = pd.read_csv(ROOT / "06_wardha_benchmark" / "step6_wardha_full_manifest.csv")
    strict_ids = set(wmeta.loc[wmeta.strict_ood.astype(str).str.lower() == "true", "patch_id"])
    tabs = [pd.read_csv(f) for f in METRIC_FILES if f.exists()]
    stored = (pd.concat(tabs, ignore_index=True) if tabs else
              pd.DataFrame(columns=["experiment_id", "scheme", "seed", "evaluation", "miou"]))
    stored = stored.drop_duplicates(["experiment_id", "scheme", "seed", "evaluation"], keep="last")

    # ---------- load per-patch confusions
    C = {}
    for f in PATCH_DIR.glob("exp*_patch_confusions.npz"):
        n = f.name
        scheme = next((s for s in SCHEMES if f"_{s}_" in n), None)
        if scheme is None:
            continue
        exp = int(n[3:5])
        seed = int(n.split("_seed")[1].split("_")[0])
        C[(exp, scheme, seed)] = np.load(f)
    keys = sorted(C)
    log(f"Per-patch files: {len(keys)}  "
        f"{pd.Series([k[1] for k in keys]).value_counts().to_dict()}")

    # ---------- R1 run level from checkpoints + reproduction check
    runs, chk = [], []
    for (exp, s, seed) in keys:
        z = C[(exp, s, seed)]
        ws = np.isin(z["wardha_patch_id"], list(strict_ids))
        for ev, conf in [("Nagpur_internal_validation", z["val_conf"].sum(0)),
                         ("Wardha_strict_20km", z["wardha_conf"][ws].sum(0)),
                         ("Wardha_full", z["wardha_conf"].sum(0))]:
            m, cl = iou(conf)
            r = {"fold": exp, "scheme": SHORT[s], "seed": seed, "evaluation": ev, "miou": m}
            for k, c in enumerate(CLASS_NAMES):
                r["iou_" + c] = cl[k]
            runs.append(r)
            st = stored[(stored.experiment_id == exp) & (stored.scheme == s) &
                        (stored.seed == seed) & (stored.evaluation == ev)]
            if len(st):
                chk.append({"fold": exp, "scheme": s, "seed": seed, "evaluation": ev,
                            "recomputed": m, "stored": float(st.miou.iloc[0]),
                            "abs_diff": abs(m - float(st.miou.iloc[0]))})
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "R1_run_level_from_checkpoints.csv", index=False)
    chk = pd.DataFrame(chk)
    chk.to_csv(OUT / "R1_reproduction_check.csv", index=False)
    if len(chk):
        log(f"Reproduction check: {len(chk)} comparisons, max |diff| = {chk.abs_diff.max():.5f}")

    log("\n=== R1  Run-level mIoU (mean over folds x seeds) ===")
    log(runs.pivot_table(index="scheme", columns="evaluation", values="miou",
                         aggfunc=["mean", "std", "count"]).round(4).to_string())

    contrasts = []
    for ev in ["Nagpur_internal_validation", "Wardha_strict_20km", "Wardha_full"]:
        w = runs[runs.evaluation == ev].pivot_table(index=["fold", "seed"], columns="scheme",
                                                    values="miou").reset_index()
        for a, b in [("B", "C"), ("B", "E"), ("E", "C"), ("B", "D"), ("D", "C")]:
            if a in w and b in w:
                ww = w.dropna(subset=[a, b]).copy()
                ww["d"] = ww[a] - ww[b]
                bt = hboot_runs(ww, "d")
                contrasts.append({"evaluation": ev, "contrast": f"{a}-{b}", "n_pairs": len(ww),
                                  "n_folds": ww.fold.nunique(), "n_seeds": ww.seed.nunique(),
                                  "estimate": ww.d.mean(),
                                  "ci95_low": np.percentile(bt, 2.5),
                                  "ci95_high": np.percentile(bt, 97.5),
                                  "ci90_low": np.percentile(bt, 5),
                                  "ci90_high": np.percentile(bt, 95),
                                  "folds_positive": int((ww.groupby("fold").d.mean() > 0).sum())})
        # share of B-C internal drop removed by matching
        if ev == "Nagpur_internal_validation" and {"B", "C", "D"} <= set(w.columns):
            ww = w.dropna(subset=["B", "C", "D"]).copy()
            folds = sorted(ww.fold.unique())
            share = []
            for _ in range(N_BOOT):
                pk = np.concatenate([ww[ww.fold == f].sample(frac=1, replace=True,
                                     random_state=int(RNG.integers(1e9))).index
                                     for f in RNG.choice(folds, len(folds))])
                s_ = ww.loc[pk]
                bc = (s_.B - s_.C).mean()
                share.append((s_.D - s_.C).mean() / bc if abs(bc) > 1e-6 else np.nan)
            est = (ww.D - ww.C).mean() / (ww.B - ww.C).mean()
            contrasts.append({"evaluation": ev, "contrast": "share_of_B-C_removed_by_matching",
                              "n_pairs": len(ww), "estimate": est,
                              "ci95_low": np.nanpercentile(share, 2.5),
                              "ci95_high": np.nanpercentile(share, 97.5)})
        if ev == "Nagpur_internal_validation" and {"B", "C", "E"} <= set(w.columns):
            ww = w.dropna(subset=["B", "C", "E"]).copy()
            folds = sorted(ww.fold.unique())
            share = []
            for _ in range(N_BOOT):
                pk = np.concatenate([ww[ww.fold == f].sample(frac=1, replace=True,
                                     random_state=int(RNG.integers(1e9))).index
                                     for f in RNG.choice(folds, len(folds))])
                s_ = ww.loc[pk]
                bc = (s_.B - s_.C).mean()
                share.append((s_.B - s_.E).mean() / bc if abs(bc) > 1e-6 else np.nan)
            contrasts.append({"evaluation": ev, "contrast": "share_of_B-C_due_to_composition_(B-E)/(B-C)",
                              "n_pairs": len(ww), "estimate": (ww.B - ww.E).mean() / (ww.B - ww.C).mean(),
                              "ci95_low": np.nanpercentile(share, 2.5),
                              "ci95_high": np.nanpercentile(share, 97.5)})
    ct = pd.DataFrame(contrasts)
    ct.to_csv(OUT / "R1_contrasts.csv", index=False)
    log("\nPaired contrasts (hierarchical bootstrap):")
    log(ct[["evaluation", "contrast", "n_pairs", "estimate", "ci95_low", "ci95_high",
            "folds_positive"]].round(4).to_string(index=False))
    log("Reading: B-E = composition effect (no buffer in either); E-C = separation effect "
        "(same composition). Share near 1 -> drop explained by training composition.")

    # class-level internal contrasts
    crow = []
    w = runs[runs.evaluation == "Nagpur_internal_validation"]
    for c in CLASS_NAMES:
        p = w.pivot_table(index=["fold", "seed"], columns="scheme", values="iou_" + c).reset_index()
        for a, b in [("B", "C"), ("B", "E"), ("E", "C"), ("B", "D"), ("D", "C")]:
            if a in p and b in p:
                pp = p.dropna(subset=[a, b]).copy()
                pp["d"] = pp[a] - pp[b]
                bt = hboot_runs(pp, "d")
                crow.append({"class": c, "contrast": f"{a}-{b}", "estimate": pp.d.mean(),
                             "ci95_low": np.percentile(bt, 2.5),
                             "ci95_high": np.percentile(bt, 97.5)})
    cc = pd.DataFrame(crow)
    cc.to_csv(OUT / "R1_class_contrasts_internal.csv", index=False)
    log("\nInternal class IoU contrasts:")
    log(cc.pivot(index="class", columns="contrast", values="estimate").round(4).to_string())

    # ---------- distances of validation patches to nearest B training patch
    geo = man.drop_duplicates("patch_id").set_index("patch_id")[["left", "bottom", "right", "top",
                                                                  "center_x", "center_y"]]
    dist = {}
    for exp in sorted(man.experiment_id.unique()):
        sp = man[(man.experiment_id == exp) & (man.scheme == "B_spatial")]
        v = sp[sp.role == "validation"].patch_id.to_numpy()
        t = sp[sp.role == "train"].patch_id.to_numpy()
        d = rect_min_edge_km(geo.loc[v, ["left", "bottom", "right", "top"]].to_numpy(float),
                             geo.loc[t, ["left", "bottom", "right", "top"]].to_numpy(float))
        dist.update({(exp, int(p)): dd for p, dd in zip(v, d)})

    # ---------- R2 mIoU/class IoU by distance band; R3 pixel-error boundary contrast
    log("\n=== R2  mIoU by distance band to nearest Scheme-B training patch ===")
    band_rows, class_rows, r3 = [], [], []
    pair_keys = {}
    for (exp, s, seed) in keys:
        pair_keys.setdefault((exp, seed), {})[SHORT[s]] = C[(exp, s, seed)]
    for other in ["C", "D", "E"]:
        units = [(e, sd, v["B"], v[other]) for (e, sd), v in pair_keys.items()
                 if "B" in v and other in v]
        if not units:
            continue
        recs = []
        for e, sd, zb, zo in units:
            ib = dict(zip(zb["val_patch_id"].tolist(), zb["val_conf"]))
            io = dict(zip(zo["val_patch_id"].tolist(), zo["val_conf"]))
            for p in ib:
                if p in io:
                    recs.append((e, sd, p, dist[(e, p)], ib[p], io[p]))
        dd = np.array([r[3] for r in recs])
        fold = np.array([r[0] for r in recs])
        seed = np.array([r[1] for r in recs])
        CB = np.stack([r[4] for r in recs])
        CO = np.stack([r[5] for r in recs])
        err_b = 1 - np.trace(CB, axis1=1, axis2=2) / np.maximum(CB.sum((1, 2)), 1)
        err_o = 1 - np.trace(CO, axis1=1, axis2=2) / np.maximum(CO.sum((1, 2)), 1)

        def band_stat(mask, idx_units):
            mb, mo, cb_, co_ = [], [], [], []
            for (f, sd) in idx_units:
                sel = mask & (fold == f) & (seed == sd)
                if sel.sum() == 0:
                    continue
                a, ca = iou(CB[sel].sum(0))
                b, cb2 = iou(CO[sel].sum(0))
                mb.append(a); mo.append(b); cb_.append(ca); co_.append(cb2)
            return (np.mean(mb), np.mean(mo), np.nanmean(np.stack(cb_), 0),
                    np.nanmean(np.stack(co_), 0))

        all_units = sorted(set(zip(fold.tolist(), seed.tolist())))
        groups = [("ALL", np.ones(len(dd), bool))] + \
                 [(lab, (dd > lo) & (dd <= hi)) for lo, hi, lab in BANDS]
        for name, m in groups:
            if m.sum() < 20:
                continue
            mb, mo, cb_, co_ = band_stat(m, all_units)
            folds_here = sorted(set(fold[m]))
            boots, cboots = [], []
            for _ in range(N_BOOT // 3):
                us = []
                for f in RNG.choice(folds_here, len(folds_here)):
                    sds = sorted(set(seed[(fold == f) & m]))
                    us += [(f, s_) for s_ in RNG.choice(sds, len(sds))]
                a, b, x, y = band_stat(m, us)
                boots.append(a - b)
                cboots.append(x - y)
            cbt = np.stack(cboots)
            comp = CB[m].sum((0, 2)) / CB[m].sum()
            band_rows.append({"comparison": f"B vs {other}", "band": name, "n_patch_runs": int(m.sum()),
                              "n_folds": len(folds_here), "miou_B": mb, f"miou_other": mo,
                              "B_minus_other": mb - mo,
                              "ci95_low": np.percentile(boots, 2.5),
                              "ci95_high": np.percentile(boots, 97.5),
                              "pixel_err_other_minus_B": float((err_o - err_b)[m].mean()),
                              "ref_frac_Built_up": comp[2]})
            for k, c in enumerate(CLASS_NAMES):
                class_rows.append({"comparison": f"B vs {other}", "band": name, "class": c,
                                   "B_minus_other": cb_[k] - co_[k],
                                   "ci95_low": np.nanpercentile(cbt[:, k], 2.5),
                                   "ci95_high": np.nanpercentile(cbt[:, k], 97.5)})
        near, far = dd <= 5, dd > 10
        if near.sum() > 10 and far.sum() > 10:
            diff = err_o - err_b
            est = diff[near].mean() - diff[far].mean()
            b = []
            uf = np.unique(fold)
            for _ in range(N_BOOT):
                pk = RNG.choice(uf, len(uf))
                sel = np.concatenate([np.where(fold == f)[0] for f in pk])
                n_, f_ = near[sel], far[sel]
                if n_.any() and f_.any():
                    b.append(diff[sel][n_].mean() - diff[sel][f_].mean())
            r3.append({"comparison": f"{other} minus B", "near_minus_far": est,
                       "ci95_low": np.percentile(b, 2.5), "ci95_high": np.percentile(b, 97.5),
                       "overall_mean_diff": diff.mean()})
    br = pd.DataFrame(band_rows)
    cr = pd.DataFrame(class_rows)
    br.to_csv(OUT / "R2_miou_by_distance_band.csv", index=False)
    cr.to_csv(OUT / "R2_class_iou_by_distance_band.csv", index=False)
    if len(br):
        log(br[["comparison", "band", "n_patch_runs", "n_folds", "miou_B", "miou_other",
                "B_minus_other", "ci95_low", "ci95_high", "pixel_err_other_minus_B"]]
            .round(4).to_string(index=False))
        log("\nClass IoU, B minus other, by band:")
        for comp_name, g in cr.groupby("comparison"):
            log(f"-- {comp_name}")
            order = ["ALL"] + [lab for _, _, lab in BANDS]
            tab = g.pivot(index="class", columns="band", values="B_minus_other")
            log(tab[[c for c in order if c in tab.columns]].round(4).to_string())
    if r3:
        log("\n=== R3  Pixel-error boundary contrast (near <=5 km minus far >10 km) ===")
        log(pd.DataFrame(r3).round(4).to_string(index=False))
        pd.DataFrame(r3).to_csv(OUT / "R3_boundary_contrast.csv", index=False)

    # ---------- R4 variogram of seed-averaged out-of-fold error
    log("\n=== R4  Out-of-fold error semivariogram (seed-averaged) ===")
    fits, vgs = [], []
    for s in SCHEMES:
        recs = []
        for (exp, sc, seed), z in C.items():
            if sc != s:
                continue
            cf = z["val_conf"]
            e = 1 - np.trace(cf, axis1=1, axis2=2) / np.maximum(cf.sum((1, 2)), 1)
            recs.append(pd.DataFrame({"fold": exp, "seed": seed, "patch_id": z["val_patch_id"],
                                      "err": e}))
        if not recs:
            continue
        e = pd.concat(recs).groupby(["fold", "patch_id"]).agg(err=("err", "mean"),
                                                              n_seeds=("seed", "nunique")).reset_index()
        if e.patch_id.nunique() < 200:
            continue
        xy = geo.loc[e.patch_id, ["center_x", "center_y"]].to_numpy(float)
        for lab, z_ in [("raw", e.err.to_numpy()),
                        ("fold_centred", (e.err - e.groupby("fold").err.transform("mean")).to_numpy())]:
            vg = variogram(xy, z_)
            vg["scheme"], vg["version"] = SHORT[s], lab
            vgs.append(vg)
            f = fit_exp(vg)
            f.update({"scheme": SHORT[s], "version": lab, "n_patches": len(e),
                      "seeds_per_patch": int(e.n_seeds.median())})
            fits.append(f)
    if fits:
        pd.concat(vgs).to_csv(OUT / "R4_error_semivariograms.csv", index=False)
        ft = pd.DataFrame(fits)
        ft.to_csv(OUT / "R4_error_variogram_fits.csv", index=False)
        log(ft.round(3).to_string(index=False))

    # ---------- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        if fits:
            v = pd.concat(vgs)
            for (sc, ver), g in v[v.version == "fold_centred"].groupby(["scheme", "version"]):
                ax[0].plot(g.lag_mean_km, g.semivariance, "o-", ms=3, label=f"Scheme {sc}")
            ax[0].axvline(20, ls="--", c="k", lw=0.8)
            ax[0].set_xlabel("Lag (km)")
            ax[0].set_ylabel("Semivariance (fold-centred pixel error)")
            ax[0].set_title("(a) Spatial dependence of prediction errors")
            ax[0].legend(frameon=False)
        if len(br):
            for i, (cmp_, g) in enumerate(br[br.band != "ALL"].groupby("comparison")):
                x = np.arange(len(g)) + (i - 0.5) * 0.18
                ax[1].errorbar(x, g.B_minus_other, yerr=[g.B_minus_other - g.ci95_low,
                                                         g.ci95_high - g.B_minus_other],
                               fmt="o", capsize=3, label=cmp_)
                ax[1].set_xticks(np.arange(len(g)))
                ax[1].set_xticklabels(g.band, rotation=30, ha="right")
            ax[1].axhline(0, c="k", lw=0.8)
            ax[1].set_ylabel("mIoU difference (B minus other)")
            ax[1].set_title("(b) Same validation patches, by distance\nto nearest Scheme-B training patch")
            ax[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "R_figure_dependence_and_bands.png", dpi=300)
        plt.close(fig)
    except Exception as ex:  # noqa: BLE001
        log(f"(figure skipped: {ex})")
    (OUT / "summary_17.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nOutputs: {OUT}")


def main():
    log(f"Project folder: {ROOT}")
    if not ANALYSIS_ONLY:
        run_inference()
        log("\nStarting Stage 2 in a separate process ...")
        rc = subprocess.call([sys.executable, __file__, str(ROOT), "--analysis-only"])
        if rc != 0:
            print("Stage 2 failed; run again with --analysis-only to see the error.")
        return
    analysis()


if __name__ == "__main__":
    main()
