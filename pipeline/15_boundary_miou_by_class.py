"""
15_boundary_miou_by_class.py
============================
Follow-up to 14_per_patch_errors_A2.py. No inference; uses the saved
per-patch confusion matrices in 14_per_patch_errors\\per_patch\\.

Question: per-patch PIXEL error suggests Scheme C is worse only next to the
fold boundary and better in the fold interior, yet C has lower internal mIoU.
mIoU is a macro average, so rare classes (e.g. Built-up, water) weigh as much
as Cropland. This script recomputes, for the SAME validation patches under
B and C (seed 42):
  1. overall mIoU and class IoU (B, C, B-C) from summed confusions
  2. the same within each distance band to the nearest Scheme-B training patch
  3. class composition of each band
with fold-cluster bootstrap intervals for B-C.

Usage:
    python 15_boundary_miou_by_class.py "<PROJECT_DIR>"
Outputs: <root>\\14_per_patch_errors\\A2b_*.csv and summary_A2b.txt
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else PROJECT_DIR)
OUT = ROOT / "14_per_patch_errors"
PATCH_DIR = OUT / "per_patch"
CLASS_NAMES = ["Tree_cover", "Cropland", "Built_up", "Open_land", "Permanent_water"]
K = 5
N_BOOT = 3000
RNG = np.random.default_rng(7)
BANDS = [(-0.001, 0.001, "touching (0 km)"), (0.001, 5, "0-5 km"),
         (5, 10, "5-10 km"), (10, 20, "10-20 km"), (20, 1e9, ">20 km")]
LOG = []


def log(m=""):
    print(m)
    LOG.append(str(m))


def iou(conf):
    inter = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - inter
    v = np.divide(inter, union, out=np.full(K, np.nan), where=union > 0)
    return np.nanmean(v), v


def load_conf(exp, scheme):
    z = np.load(PATCH_DIR / f"exp{exp:02d}_{scheme}_seed42_patch_confusions.npz")
    return dict(zip(z["val_patch_id"].tolist(), z["val_conf"]))


def main():
    pp = pd.read_csv(OUT / "A2_paired_B_C_patches.csv")
    conf = {}
    for exp in range(1, 6):
        conf[(exp, "B")] = load_conf(exp, "B_spatial")
        conf[(exp, "C")] = load_conf(exp, "C_buffered")

    def stack(df, s):
        return np.stack([conf[(e, s)][p] for e, p in zip(df.experiment_id, df.patch_id)])

    pp["band"] = None
    for lo, hi, lab in BANDS:
        pp.loc[(pp.dist_to_B_train_km > lo) & (pp.dist_to_B_train_km <= hi), "band"] = lab
    CBm = stack(pp, "B")
    CCm = stack(pp, "C")

    def metrics(mask_rows, by_fold=True):
        """mIoU computed per fold then averaged (as in the paper), plus pooled."""
        out = {}
        folds = pp.experiment_id.to_numpy()
        for s, M in [("B", CBm), ("C", CCm)]:
            per_fold = []
            for f in np.unique(folds[mask_rows]):
                sel = mask_rows & (folds == f)
                per_fold.append(iou(M[sel].sum(0)))
            out[s + "_miou_foldmean"] = np.mean([m for m, _ in per_fold])
            pooled_m, pooled_c = iou(M[mask_rows].sum(0))
            out[s + "_miou_pooled"] = pooled_m
            out[s + "_class"] = np.nanmean(np.stack([c for _, c in per_fold]), axis=0)
        return out

    def boot_diff(mask_rows):
        folds = pp.experiment_id.to_numpy()
        uf = np.unique(folds[mask_rows])
        res, cls = [], []
        for _ in range(N_BOOT):
            pick = RNG.choice(uf, len(uf))
            ms, cs = [], []
            for f in pick:
                sel = mask_rows & (folds == f)
                mb, cb = iou(CBm[sel].sum(0))
                mc, cc = iou(CCm[sel].sum(0))
                ms.append(mb - mc)
                cs.append(cb - cc)
            res.append(np.mean(ms))
            cls.append(np.nanmean(np.stack(cs), axis=0))
        return np.percentile(res, [2.5, 97.5]), np.nanpercentile(np.stack(cls), [2.5, 97.5], axis=0)

    rows, crow = [], []
    groups = [("ALL validation patches", np.ones(len(pp), bool))] + \
             [(lab, (pp.band == lab).to_numpy()) for _, _, lab in BANDS]
    for name, m in groups:
        if m.sum() < 20:
            continue
        mt = metrics(m)
        (lo, hi), cci = boot_diff(m)
        comp = CBm[m].sum((0, 2))
        comp = comp / comp.sum()
        r = {"subset": name, "n_patches": int(m.sum()),
             "n_folds": int(pp.experiment_id[m].nunique()),
             "miou_B": mt["B_miou_foldmean"], "miou_C": mt["C_miou_foldmean"],
             "B_minus_C": mt["B_miou_foldmean"] - mt["C_miou_foldmean"],
             "ci95_low": lo, "ci95_high": hi,
             "pixel_error_C_minus_B": float((pp.pixel_error_C - pp.pixel_error)[m].mean())}
        for k, c in enumerate(CLASS_NAMES):
            r[f"ref_frac_{c}"] = comp[k]
        rows.append(r)
        for k, c in enumerate(CLASS_NAMES):
            crow.append({"subset": name, "class": c, "iou_B": mt["B_class"][k],
                         "iou_C": mt["C_class"][k],
                         "B_minus_C": mt["B_class"][k] - mt["C_class"][k],
                         "ci95_low": cci[0][k], "ci95_high": cci[1][k],
                         "ref_pixel_frac": comp[k]})
    a = pd.DataFrame(rows)
    c = pd.DataFrame(crow)
    a.to_csv(OUT / "A2b_miou_by_distance_band.csv", index=False)
    c.to_csv(OUT / "A2b_class_iou_by_distance_band.csv", index=False)

    log("mIoU (fold-averaged, seed 42) for the same patches under B and C:")
    log(a[["subset", "n_patches", "n_folds", "miou_B", "miou_C", "B_minus_C", "ci95_low",
           "ci95_high", "pixel_error_C_minus_B", "ref_frac_Built_up",
           "ref_frac_Permanent_water"]].round(4).to_string(index=False))
    log("\nClass IoU, B minus C (positive = buffering hurts that class):")
    log(c.pivot(index="class", columns="subset", values="B_minus_C")
        [[g for g, _ in groups if g in set(c.subset)]].round(4).to_string())
    allc = c[c.subset == "ALL validation patches"]
    log("\nAll validation patches, class B-C with 95% fold-cluster CI:")
    log(allc[["class", "iou_B", "iou_C", "B_minus_C", "ci95_low", "ci95_high",
              "ref_pixel_frac"]].round(4).to_string(index=False))
    (OUT / "summary_A2b.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
