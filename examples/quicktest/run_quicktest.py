"""
Quick test: the full decomposition workflow on a small synthetic landscape.

Runs in one to two minutes on a laptop CPU and needs no downloads, no GPU and no
deep-learning libraries. It exercises every step of the method used in the
paper, with a random-forest pixel classifier standing in for the U-Net:

  1. synthetic multispectral patches with spatially autocorrelated classes
     (a central "city" concentrates the built-up class) and a spatially
     autocorrelated spectral offset, so nearby training data help;
  2. five k-means spatial folds;
  3. Schemes A (random), B (block), C (block + buffer), D (buffered,
     composition matched to B) and E (unbuffered, composition matched to C),
     all with the same training size N;
  4. training and validation for two seeds, mIoU per run;
  5. paired contrasts B-C (buffer effect), B-E (composition effect) and
     E-C (proximity effect) with hierarchical-bootstrap intervals;
  6. the semivariogram of out-of-fold patch errors under Scheme B.

Usage
-----
    python examples/quicktest/run_quicktest.py

Outputs go to examples/quicktest/output/. The run passes if it finishes and
prints "QUICK TEST PASSED". The checks test that the code works as designed
(equal N, shared validation folds, buffer respected, composition matching,
the decomposition identity); the size and sign of the contrasts on this toy
landscape are illustrative only and are not a test of the paper's findings.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # repository root
from bufferdecomp import (rect_min_edge_km, kmeans_folds, build_fold_designs, paired_contrast,
                          equivalence_test, empirical_variogram, fit_exponential)

OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- settings
GRID = 24            # patches per side
PATCH_KM = 2.56      # 256 px x 10 m, as for Sentinel-2 in the paper
PX = 8               # pixels per patch side in this toy example
BUFFER_KM = 8.0      # scaled down from 20 km because the toy area is small
SEEDS = [0, 1]
N_FOLDS = 5
N_BOOT = 2000
K = 3
CLASS_NAMES = ["vegetation", "water", "built-up"]


def gaussian_field(n, range_cells, rng):
    """Stationary Gaussian random field on an n x n grid (FFT filtering)."""
    f = np.fft.fftfreq(n)
    kx, ky = np.meshgrid(f, f)
    spec = np.exp(-(kx ** 2 + ky ** 2) * (np.pi * range_cells) ** 2 / 4)
    z = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.sqrt(spec)))
    return (z - z.mean()) / z.std()


def make_landscape(seed=2026):
    rng = np.random.default_rng(seed)
    n = GRID * PX                                   # pixel grid
    cell_km = PATCH_KM / PX
    rc = lambda km: km / cell_km
    yy, xx = np.mgrid[0:n, 0:n] * cell_km
    c = n * cell_km / 2
    city = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * 9.0 ** 2))   # central city
    built = 2.2 * city + 0.6 * gaussian_field(n, rc(4), rng)
    water = gaussian_field(n, rc(6), rng)
    label = np.zeros((n, n), int)
    label[water > 1.1] = 1
    label[built > 1.0] = 2
    # class means in 4 bands + spatially autocorrelated offsets (unobserved
    # local conditions) that a model can only learn from nearby training data
    mu = np.array([[0.10, 0.35, 0.20, 0.10],
                   [0.05, 0.03, 0.02, 0.01],
                   [0.20, 0.24, 0.28, 0.25]])
    X = mu[label]
    for b in range(4):
        X[..., b] += 0.12 * gaussian_field(n, rc(6), rng) + 0.03 * rng.standard_normal((n, n))
    return X, label


def patches_from(X, label):
    rows, pix_X, pix_y = [], {}, {}
    for i in range(GRID):
        for j in range(GRID):
            pid = f"p{i:02d}_{j:02d}"
            sl = (slice(i * PX, (i + 1) * PX), slice(j * PX, (j + 1) * PX))
            pix_X[pid] = X[sl].reshape(-1, 4)
            pix_y[pid] = label[sl].ravel()
            left, bottom = j * PATCH_KM * 1000, i * PATCH_KM * 1000
            rows.append({"patch_id": pid, "left": left, "bottom": bottom,
                         "right": left + PATCH_KM * 1000, "top": bottom + PATCH_KM * 1000,
                         **{f"class_{k}": int((pix_y[pid] == k).sum()) for k in range(K)}})
    meta = pd.DataFrame(rows).set_index("patch_id")
    meta["cx"] = (meta.left + meta.right) / 2
    meta["cy"] = (meta.bottom + meta.top) / 2
    return meta, pix_X, pix_y


def miou(y, p):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    iou = np.divide(inter, union, out=np.full(K, np.nan), where=union > 0)
    return float(np.nanmean(iou))


def main():
    t0 = time.time()
    X, label = make_landscape()
    meta, pix_X, pix_y = patches_from(X, label)
    counts = meta[[f"class_{k}" for k in range(K)]]
    meta["fold"] = kmeans_folds(meta[["cx", "cy"]].to_numpy(), k=N_FOLDS, seed=42)
    print(f"{len(meta)} patches, {N_FOLDS} k-means folds, buffer {BUFFER_KM} km")

    # common training size: the smallest buffered pool, minus a margin so that
    # Scheme D has patches to swap with
    pools = []
    from bufferdecomp import eligible_after_buffer
    geom = meta[["left", "bottom", "right", "top"]]
    for f in range(N_FOLDS):
        val = meta.index[meta.fold == f].tolist()
        cand = meta.index[meta.fold != f].tolist()
        pools.append(len(eligible_after_buffer(cand, geom, val, BUFFER_KM)[0]))
    n_train = int(min(pools) * 0.9)
    print(f"buffered pool sizes per fold: {pools} -> N = {n_train} for every scheme")

    runs, qa_rows, err_rows, integrity = [], [], [], []
    for seed in SEEDS:
        for f in range(N_FOLDS):
            designs, qa = build_fold_designs(meta, counts, f, n_train, BUFFER_KM, seed=seed)
            dC = rect_min_edge_km(geom.loc[designs["C"]["train"]].to_numpy(float),
                                  geom.loc[designs["C"]["val"]].to_numpy(float))
            l1 = lambda x, y: float(np.abs(np.asarray(x) - np.asarray(y)).sum())
            integrity.append({
                "same_val_BCE": designs["B"]["val"] == designs["C"]["val"] == designs["E"]["val"],
                "C_respects_buffer": bool(dC.min() >= BUFFER_KM),
                "E_keeps_B_near_share": qa["near_share_E"] == qa["near_share_B"],
                "E_closer_to_C_than_B": l1(qa["frac_E"], qa["frac_C"]) <= l1(qa["frac_B"], qa["frac_C"]),
                "D_closer_to_B_than_C": qa["frac_D"] is None or
                    l1(qa["frac_D"], qa["frac_B"]) <= l1(qa["frac_C"], qa["frac_B"])})
            qa_rows.append({"seed": seed, **{k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v)
                                            for k, v in qa.items()}})
            for s, d in designs.items():
                Xtr = np.vstack([pix_X[p] for p in d["train"]])
                ytr = np.concatenate([pix_y[p] for p in d["train"]])
                rf = RandomForestClassifier(n_estimators=25, max_depth=14, min_samples_leaf=2,
                                            n_jobs=-1, random_state=seed).fit(Xtr, ytr)
                yv, pv = [], []
                for p in d["val"]:
                    pr = rf.predict(pix_X[p])
                    yv.append(pix_y[p]); pv.append(pr)
                    if s == "B":
                        err_rows.append({"seed": seed, "patch_id": p,
                                         "error": float(np.mean(pr != pix_y[p]))})
                runs.append({"scheme": s, "fold": f, "seed": seed,
                             "n_train": len(d["train"]), "n_val": len(d["val"]),
                             "miou": miou(np.concatenate(yv), np.concatenate(pv))})
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(qa_rows).to_csv(OUT / "split_qa.csv", index=False)

    print("\nMean validation mIoU by scheme:")
    print(runs.groupby("scheme").miou.agg(["mean", "std", "count"]).round(4).to_string())

    rng = np.random.default_rng(7)
    rows = []
    for a, b, name in [("B", "C", "buffer effect"), ("B", "E", "composition effect"),
                       ("E", "C", "proximity effect"), ("A", "B", "random-split optimism")]:
        r, boots = paired_contrast(runs, a, b, n_boot=N_BOOT, rng=rng)
        r["meaning"] = name
        if a == "B" and b == "E":
            eq, p, m = equivalence_test(boots, margin=0.01)
            r.update({"equivalent_within_0.01": eq, "p_tost": p, "smallest_margin": m})
        rows.append(r)
    con = pd.DataFrame(rows)
    con.to_csv(OUT / "contrasts.csv", index=False)
    print("\nPaired contrasts (hierarchical bootstrap over folds and seeds):")
    for _, r in con.iterrows():
        print(f"  {r.contrast:4s} {r.meaning:22s} {r.estimate:+.4f}  "
              f"95% CI [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]  "
              f"folds > 0: {r.folds_positive}/{r.n_folds}")

    err = pd.DataFrame(err_rows).groupby("patch_id").error.mean().to_frame()
    err["fold"] = meta.loc[err.index, "fold"]
    resid = (err.error - err.groupby("fold").error.transform("mean")).to_numpy()
    xy = meta.loc[err.index, ["cx", "cy"]].to_numpy()
    vg = empirical_variogram(xy, resid, max_lag_km=30, step_km=2.56)
    vg.to_csv(OUT / "error_variogram.csv", index=False)
    fit = fit_exponential(vg)
    print(f"\nOut-of-fold error variogram (Scheme B, fold-centred): "
          f"effective range {fit['effective_range_km']:.1f} km")

    # ---------------------------------------------------------------- checks
    c = con.set_index("contrast")
    integ = pd.DataFrame(integrity)
    checks = {
        "every scheme trained and evaluated": set(runs.scheme) >= {"A", "B", "C", "D", "E"},
        "all schemes use the same training size N": runs.n_train.nunique() == 1,
        "B, C and E share the same validation patches": integ.same_val_BCE.all(),
        "Scheme C training respects the buffer": integ.C_respects_buffer.all(),
        "Scheme E keeps B's share of nearby training patches": integ.E_keeps_B_near_share.all(),
        "Scheme E composition moved towards C": integ.E_closer_to_C_than_B.all(),
        "Scheme D composition moved towards B": integ.D_closer_to_B_than_C.all(),
        "decomposition identity (B-E) + (E-C) = (B-C)":
            abs(c.loc["B-E", "estimate"] + c.loc["E-C", "estimate"] - c.loc["B-C", "estimate"]) < 1e-9,
        "random split is optimistic (A-B > 0)": c.loc["A-B", "estimate"] > 0,
        "error variogram fitted": bool(np.isfinite(fit["effective_range_km"])),
    }
    print("\nChecks:")
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'FAIL'}] {k}")
    print(f"\nFinished in {time.time() - t0:.0f} s; outputs in {OUT}")
    if all(checks.values()):
        print("QUICK TEST PASSED")
    else:
        print("QUICK TEST FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
