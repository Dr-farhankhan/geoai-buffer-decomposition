"""
18_partition2_and_short_buffers.py
==================================
Reviewer comments 4 and 5. Training code is imported unchanged from
16_train_extra_seeds_and_matched.py (must be in the same folder).
Writes only to  <root>\\18_partition2_and_buffers\\

PART P2  SECOND SPATIAL PARTITION (comment 4)
    A new 5-fold k-means partition of the Nagpur patch centres. Among 300
    k-means starts, the one with the LOWEST agreement with the original folds
    (adjusted Rand index) is kept, subject to balanced fold sizes and a
    feasible 20-km pool. Then, exactly as in the main design:
      P2_B_spatial      random N from all non-validation patches
      P2_C_buffered     random N from patches >= 20 km (edge) from validation
      P2_E_composition  B's patches swapped (within <20 / >=20 km bands) until
                        class composition matches P2_C  (composition control)
    N = min(593, smallest 20-km pool across the new folds), same for all three.
    5 folds x 3 schemes x seeds 42/123/2026 = 45 models.

PART BUF  SHORTER BUFFERS ON THE ORIGINAL PARTITION (comment 5)
      C05_buffered  random 593 from patches >= 5 km from the validation fold
      C10_buffered  random 593 from patches >= 10 km
    5 folds x 2 distances x 3 seeds = 30 models. With B (0 km) and C (20 km)
    from the main runs this gives a 0 / 5 / 10 / 20 km dose-response curve.

Usage:
    python 18_partition2_and_short_buffers.py --build       (splits only, seconds)
    python 18_partition2_and_short_buffers.py --smoke       (1 model, 2 epochs)
    python 18_partition2_and_short_buffers.py               (train; resumable)
    python 18_partition2_and_short_buffers.py --analyze     (results, CPU only)
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import sys
import json
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = PROJECT_DIR
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = Path(ARGS[0] if ARGS else BASE_DIR)
FLAGS = {a for a in sys.argv[1:] if a.startswith("--")}

PARTS = ["P2", "BUF"]          # training order; remove one to skip it
SEEDS = [42, 123, 2026]
SHORT_BUFFERS_KM = [5.0, 10.0]
DCRIT_KM = 20.0
N_MAX = 593
N_KMEANS_STARTS = 300
MIN_FOLD_SHARE, MAX_FOLD_SHARE = 0.12, 0.28
MIN_FEASIBLE_N = 450
SPLIT_SEED = 2027
MIN_PER_MODEL = 17             # your measured time per 40-epoch model (minutes)
N_BOOT = 5000
CLASS_NAMES = ["Tree_cover", "Cropland", "Built_up", "Open_land", "Permanent_water"]

OUT = ROOT / "18_partition2_and_buffers"
SPLITS = OUT / "splits"
SPLITS.mkdir(parents=True, exist_ok=True)


def load_16():
    path = ROOT / "16_train_extra_seeds_and_matched.py"
    if not path.exists():
        sys.exit(f"Needs {path.name} in the project folder.")
    saved = sys.argv
    sys.argv = [str(path)]                      # keep 16 out of its own smoke mode
    spec = importlib.util.spec_from_file_location("s16", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = saved
    return mod


def patch_table(s16):
    meta = pd.read_csv(s16.NMETA)
    img = ROOT / "02_patch_extraction" / "nagpur" / "images"
    msk = ROOT / "02_patch_extraction" / "nagpur" / "masks"
    meta["image_path"] = meta.image_file.map(lambda f: str(img / f))
    meta["mask_path"] = meta.mask_file.map(lambda f: str(msk / f))
    counts = pd.read_csv(s16.NAUD).set_index("patch_id")[[f"class_{k}_pixels" for k in range(5)]]
    return meta, counts


def rows_for(meta, exp, scheme, train_ids, val_ids, fold_col=None):
    m = meta.set_index("patch_id")
    out = []
    for role, ids in [("train", train_ids), ("validation", val_ids)]:
        t = m.loc[list(ids)].reset_index()[["patch_id", "image_path", "mask_path", "center_x",
                                             "center_y", "left", "bottom", "right", "top"]]
        t.insert(0, "role", role)
        t.insert(0, "scheme", scheme)
        t.insert(0, "experiment_id", exp)
        out.append(t)
    return out


# ==========================================================================
# BUILD SPLITS
# ==========================================================================
def build_partition2(s16, meta, counts):
    f_man = SPLITS / "step18_P2_split_manifest.csv"
    if f_man.exists():
        print("Partition-2 splits already built.")
        return pd.read_csv(f_man)
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    orig = pd.read_csv(ROOT / "04_buffer_feasibility" / "step4_spatial_fold_assignments.csv")
    cfg_path = ROOT / "04_buffer_feasibility" / "step4_configuration.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        print(f"Original partition: method={cfg.get('fold_method')}, "
              f"seed={cfg.get('fold_random_seed')}, folds={cfg.get('spatial_folds')}")
    meta_o = meta.merge(orig[["patch_id", "spatial_fold"]], on="patch_id")
    xy = meta_o[["center_x", "center_y"]].to_numpy(float)
    geom = meta_o.set_index("patch_id")[["left", "bottom", "right", "top"]]
    ids = meta_o.patch_id.to_numpy()

    print(f"Searching {N_KMEANS_STARTS} k-means starts for a partition unlike the original ...")
    cands = []
    seen = set()
    for rs in range(N_KMEANS_STARTS):
        lab = KMeans(n_clusters=5, n_init=1, random_state=10_000 + rs).fit_predict(xy)
        key = tuple(np.bincount(lab, minlength=5))
        sizes = np.bincount(lab, minlength=5) / len(lab)
        if sizes.min() < MIN_FOLD_SHARE or sizes.max() > MAX_FOLD_SHARE:
            continue
        ari = adjusted_rand_score(meta_o.spatial_fold, lab)
        sig = (round(ari, 4), key)
        if sig in seen:
            continue
        seen.add(sig)
        cands.append((ari, rs, lab))
    cands.sort(key=lambda t: t[0])
    chosen = None
    for ari, rs, lab in cands[:40]:
        pools = []
        for f in range(5):
            v = ids[lab == f]
            c = ids[lab != f]
            d = s16.rect_min_edge_km(geom.loc[c].to_numpy(float), geom.loc[v].to_numpy(float))
            pools.append(int((d >= DCRIT_KM).sum()))
        if min(pools) >= MIN_FEASIBLE_N:
            chosen = (ari, rs, lab, pools)
            break
    if chosen is None:
        sys.exit("No alternative partition with a feasible 20-km pool found; "
                 "lower MIN_FEASIBLE_N or MIN_FOLD_SHARE.")
    ari, rs, lab, pools = chosen
    N = min(N_MAX, min(pools))
    print(f"Chosen k-means start {rs}: ARI with original = {ari:.3f}; "
          f"20-km pools = {pools}; N = {N}")

    rng = np.random.default_rng(SPLIT_SEED)
    rows, qa = [], []
    fold_of = dict(zip(ids, lab + 1))
    for f in range(5):
        exp = f + 1
        v = ids[lab == f]
        c = ids[lab != f]
        d = s16.rect_min_edge_km(geom.loc[c].to_numpy(float), geom.loc[v].to_numpy(float))
        elig = c[d >= DCRIT_KM]
        b_tr = rng.choice(c, N, replace=False).tolist()
        c_tr = rng.choice(elig, N, replace=False).tolist()
        band = {p: int(dd >= DCRIT_KM) for p, dd in zip(c, d)}
        tc = counts.loc[c_tr].to_numpy(float).sum(0)
        target = tc / tc.sum()
        e_tr, e_frac, _ = s16.match_composition(b_tr, c.tolist(), counts, target, rng, band=band)
        tb = counts.loc[b_tr].to_numpy(float).sum(0)
        b_frac = tb / tb.sum()
        rows += rows_for(meta_o, exp, "P2_B_spatial", b_tr, v)
        rows += rows_for(meta_o, exp, "P2_C_buffered", c_tr, v)
        rows += rows_for(meta_o, exp, "P2_E_composition", e_tr, v)
        rec = {"experiment_id": exp, "n_validation": len(v), "pool_20km": len(elig), "N": N,
               "pct_B_within_20km": 100 * np.mean([band[p] == 0 for p in b_tr]),
               "pct_E_within_20km": 100 * np.mean([band[p] == 0 for p in e_tr]),
               "L1_B_vs_C": np.abs(b_frac - target).sum(),
               "L1_E_vs_C": np.abs(e_frac - target).sum()}
        for k, cn in enumerate(CLASS_NAMES):
            rec[f"B_{cn}"], rec[f"C_{cn}"], rec[f"E_{cn}"] = b_frac[k], target[k], e_frac[k]
        qa.append(rec)
        print(f"  P2 fold {exp}: val={len(v)}  20-km pool={len(elig)}  "
              f"built-up B={b_frac[2]:.4f} C={target[2]:.4f} E={e_frac[2]:.4f}  "
              f"L1 E vs C={rec['L1_E_vs_C']:.4f}")
    m = pd.concat(rows, ignore_index=True)
    m.to_csv(f_man, index=False)
    pd.DataFrame(qa).to_csv(SPLITS / "step18_P2_split_qa.csv", index=False)
    pd.DataFrame({"patch_id": list(fold_of), "fold_partition2": list(fold_of.values())}).merge(
        orig[["patch_id", "spatial_fold"]], on="patch_id").to_csv(
        SPLITS / "step18_P2_fold_assignments.csv", index=False)
    (SPLITS / "step18_P2_info.json").write_text(json.dumps(
        {"kmeans_random_state": 10_000 + rs, "ARI_vs_original": ari, "pools_20km": pools,
         "N": N, "starts_searched": N_KMEANS_STARTS}, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
        for a, labs, t in [(ax[0], meta_o.spatial_fold.to_numpy(), "Original partition"),
                           (ax[1], lab + 1, f"Partition 2 (ARI = {ari:.2f})")]:
            sc = a.scatter(xy[:, 0] / 1000, xy[:, 1] / 1000, c=labs, s=6, cmap="tab10")
            a.set_title(t)
            a.set_aspect("equal")
            a.set_xlabel("Easting (km)")
        ax[0].set_ylabel("Northing (km)")
        fig.tight_layout()
        fig.savefig(SPLITS / "step18_partitions_map.png", dpi=200)
        plt.close(fig)
    except Exception:  # noqa: BLE001
        pass
    return m


def build_buffers(s16, meta, counts):
    f_man = SPLITS / "step18_BUF_split_manifest.csv"
    if f_man.exists():
        print("Short-buffer splits already built.")
        return pd.read_csv(f_man)
    man = pd.read_csv(s16.STEP5)
    geom = meta.set_index("patch_id")[["left", "bottom", "right", "top"]]
    rng = np.random.default_rng(SPLIT_SEED + 1)
    rows, qa = [], []
    for exp in sorted(man.experiment_id.unique()):
        sub = man[(man.experiment_id == exp) & (man.scheme == "B_spatial")]
        v = sub[sub.role == "validation"].patch_id.to_numpy()
        c = np.array([p for p in meta.patch_id if p not in set(v)])
        d = s16.rect_min_edge_km(geom.loc[c].to_numpy(float), geom.loc[v].to_numpy(float))
        for km in SHORT_BUFFERS_KM:
            elig = c[d >= km]
            if len(elig) < N_MAX:
                sys.exit(f"fold {exp}: only {len(elig)} patches beyond {km} km")
            tr = rng.choice(elig, N_MAX, replace=False).tolist()
            scheme = f"C{int(km):02d}_buffered"
            rows += rows_for(meta, exp, scheme, tr, v)
            t = counts.loc[tr].to_numpy(float).sum(0)
            rec = {"experiment_id": exp, "buffer_km": km, "pool": len(elig),
                   "min_edge_km": float(d[np.isin(c, tr)].min())}
            for k, cn in enumerate(CLASS_NAMES):
                rec[f"frac_{cn}"] = t[k] / t.sum()
            qa.append(rec)
            print(f"  fold {exp} {km:>4.0f} km: pool={len(elig)}  built-up={rec['frac_Built_up']:.4f}")
    m = pd.concat(rows, ignore_index=True)
    m.to_csv(f_man, index=False)
    pd.DataFrame(qa).to_csv(SPLITS / "step18_BUF_split_qa.csv", index=False)
    return m


# ==========================================================================
# TRAIN
# ==========================================================================
def train(s16, m_p2, m_buf):
    smoke = "--smoke" in FLAGS
    out = ROOT / ("18_partition2_and_buffers_SMOKE" if smoke else "18_partition2_and_buffers")
    for d in [out, out / "checkpoints", out / "run_results", out / "histories"]:
        d.mkdir(parents=True, exist_ok=True)
    s16.OUT = out
    s16.EPOCHS = 2 if smoke else 40

    jobs = []
    if "P2" in PARTS:
        n = int(m_p2[m_p2.role == "train"].groupby(["experiment_id", "scheme"]).size().iloc[0])
        p = [(e, s, sd) for sd in SEEDS for e in range(1, 6)
             for s in ["P2_B_spatial", "P2_C_buffered", "P2_E_composition"]]
        jobs.append((m_p2, n, p))
    if "BUF" in PARTS:
        p = [(e, f"C{int(km):02d}_buffered", sd) for sd in SEEDS for e in range(1, 6)
             for km in SHORT_BUFFERS_KM]
        jobs.append((m_buf, N_MAX, p))
    if smoke:
        jobs = [(jobs[0][0], jobs[0][1], jobs[0][2][:1])]
    total = sum(len(p) for _, _, p in jobs)
    done = len(list((out / "run_results").glob("*_metrics.csv")))
    print(f"\nModels planned: {total}; already finished: {done}; "
          f"estimated time left: {(total - done) * MIN_PER_MODEL / 60:.1f} h "
          f"at {MIN_PER_MODEL} min/model")
    for manifest, n, plan in jobs:
        s16.N_TRAIN = n
        s16.train_all(plan, manifest)
    files = sorted((out / "run_results").glob("*_metrics.csv"))
    if files:
        pd.concat([pd.read_csv(f) for f in files]).to_csv(out / "step18_all_run_metrics.csv",
                                                           index=False)


# ==========================================================================
# ANALYZE
# ==========================================================================
def hboot(df, col, rng):
    folds = sorted(df.fold.unique())
    by = {f: df[df.fold == f][col].to_numpy() for f in folds}
    b = np.empty(N_BOOT)
    for i in range(N_BOOT):
        b[i] = np.concatenate([rng.choice(by[f], len(by[f])) for f in rng.choice(folds, len(folds))]).mean()
    return b


def contrast_table(runs, pairs, label, rng):
    rows = []
    for ev in ["Nagpur_internal_validation", "Wardha_strict_20km", "Wardha_full"]:
        w = runs[runs.evaluation == ev].pivot_table(index=["fold", "seed"], columns="S",
                                                    values="miou").reset_index()
        for a, b in pairs:
            if a in w and b in w:
                ww = w.dropna(subset=[a, b]).copy()
                ww["d"] = ww[a] - ww[b]
                bt = hboot(ww, "d", rng)
                rows.append({"design": label, "evaluation": ev, "contrast": f"{a}-{b}",
                             "n_pairs": len(ww), "estimate": ww.d.mean(),
                             "ci95_low": np.percentile(bt, 2.5), "ci95_high": np.percentile(bt, 97.5),
                             "ci90_low": np.percentile(bt, 5), "ci90_high": np.percentile(bt, 95),
                             "folds_positive": int((ww.groupby("fold").d.mean() > 0).sum())})
    return rows


def analyze():
    rng = np.random.default_rng(20261214)
    res = OUT / "step18_all_run_metrics.csv"
    if not res.exists():
        sys.exit("No results yet: run training first.")
    new = pd.read_csv(res)
    orig = pd.concat([pd.read_csv(ROOT / "08_model_training" / "step8_all_run_metrics.csv"),
                      pd.read_csv(ROOT / "16_extra_training" / "step16_all_run_metrics.csv")])
    orig = orig.drop_duplicates(["experiment_id", "scheme", "seed", "evaluation"], keep="last")
    allr = pd.concat([orig, new], ignore_index=True).rename(columns={"experiment_id": "fold"})
    name = {"B_spatial": "B", "C_buffered": "C", "E_composition": "E", "D_matched": "D",
            "A_random": "A", "P2_B_spatial": "B", "P2_C_buffered": "C", "P2_E_composition": "E",
            "C05_buffered": "C05", "C10_buffered": "C10"}
    allr["S"] = allr.scheme.map(name)
    lines = []

    def log(s=""):
        print(s)
        lines.append(str(s))

    rows = []
    p1 = allr[allr.scheme.isin(["B_spatial", "C_buffered", "E_composition"])]
    p2 = allr[allr.scheme.str.startswith("P2_")]
    rows += contrast_table(p1, [("B", "C"), ("B", "E"), ("E", "C")], "Partition 1 (original)", rng)
    if len(p2):
        rows += contrast_table(p2, [("B", "C"), ("B", "E"), ("E", "C")], "Partition 2", rng)
    buf = allr[allr.scheme.isin(["B_spatial", "C05_buffered", "C10_buffered", "C_buffered"])]
    if (buf.S == "C05").any():
        rows += contrast_table(buf, [("B", "C05"), ("B", "C10"), ("B", "C"), ("C05", "C10"),
                                     ("C10", "C")], "Buffer dose-response (partition 1)", rng)
    ct = pd.DataFrame(rows)
    ct.to_csv(OUT / "R18_contrasts.csv", index=False)
    log("=== Paired contrasts (mIoU; hierarchical bootstrap over folds, then seeds) ===")
    for d, g in ct.groupby("design", sort=False):
        log(f"\n-- {d}")
        log(g[["evaluation", "contrast", "n_pairs", "estimate", "ci95_low", "ci95_high",
               "folds_positive"]].round(4).to_string(index=False))

    log("\n=== Mean mIoU by scheme ===")
    for lab, g in [("Partition 1", p1), ("Partition 2", p2), ("Buffer series", buf)]:
        if len(g):
            log(f"-- {lab}")
            log(g.pivot_table(index="S", columns="evaluation", values="miou",
                              aggfunc=["mean", "count"]).round(4).to_string())

    if (buf.S == "C05").any():
        km = {"B": 0, "C05": 5, "C10": 10, "C": 20}
        dr = (buf.groupby(["S", "evaluation"]).miou.agg(["mean", "std", "count"]).reset_index())
        dr["buffer_km"] = dr.S.map(km)
        dr.sort_values(["evaluation", "buffer_km"]).to_csv(OUT / "R18_dose_response.csv", index=False)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5.5, 4))
            for ev, mk in [("Nagpur_internal_validation", "o-"), ("Wardha_strict_20km", "s--")]:
                g = dr[dr.evaluation == ev].sort_values("buffer_km")
                se = g["std"] / np.sqrt(g["count"])
                ax.errorbar(g.buffer_km, g["mean"], yerr=1.96 * se, fmt=mk, capsize=3,
                            label="Internal (Nagpur)" if ev.startswith("Nagpur") else "Strict Wardha")
            ax.set_xlabel("Buffer distance (km)")
            ax.set_ylabel("mIoU")
            ax.set_xticks([0, 5, 10, 20])
            ax.legend(frameon=False)
            ax.set_title("Buffer dose-response (3 seeds x 5 folds)")
            fig.tight_layout()
            fig.savefig(OUT / "R18_dose_response.png", dpi=300)
            plt.close(fig)
        except Exception as ex:  # noqa: BLE001
            log(f"(figure skipped: {ex})")
    (OUT / "summary_18.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nOutputs in {OUT}")


def main():
    if "--analyze" in FLAGS:
        analyze()
        return
    s16 = load_16()
    meta, counts = patch_table(s16)
    m_p2 = build_partition2(s16, meta, counts)
    m_buf = build_buffers(s16, meta, counts)
    if "--build" in FLAGS:
        print("\nSplits built. Check splits\\step18_partitions_map.png and the QA files.")
        return
    train(s16, m_p2, m_buf)
    print("\nTraining finished. Now run with --analyze")


if __name__ == "__main__":
    main()
