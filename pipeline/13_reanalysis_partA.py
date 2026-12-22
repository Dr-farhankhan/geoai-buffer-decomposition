"""
13_reanalysis_partA.py
======================
Reanalysis for the reviewer comments that need NO new model training.
Uses only tables already in the project folder.

  A1  Accuracy of internal estimates (comment 2):
      per-run gap, mean absolute gap, RMSE, bias^2 + variance split,
      and a paired B-vs-C test on squared error.
  A3  How the training set changes between B and C (comment 1):
      class composition, per-feature shift, energy distance, and a
      dissimilarity index (DI, after Meyer & Pebesma 2021) of the
      validation fold relative to each training set; plus a direct
      comparison of the patches removed by the buffer vs the patches
      that replaced them.
  A4  How hard / how representative each held-out fold is (comment 3):
      fold composition vs Wardha, DI vs training, and fold-level
      association with internal mIoU and the internal-external gap.
  A5  Robustness of the B-C contrast (comment 4):
      hierarchical bootstrap (folds, then seeds within folds),
      leave-one-fold-out contrasts, per-fold contrasts.
  A6  Equivalence on Wardha (comment 6):
      TOST-style bootstrap equivalence at several margins and the
      smallest margin at which equivalence would hold.

Usage (Anaconda Prompt):
    cd /d "<PROJECT_DIR>"
    python 13_reanalysis_partA.py "<PROJECT_DIR>"

Needs: numpy, pandas, matplotlib. (scipy optional.)
Writes everything to  <root>\\13_reanalysis_partA\\  and changes nothing else.
"""

import os as _os
PROJECT_DIR = _os.environ.get("GEOAI_PROJECT_DIR", ".")  # folder holding the project data (see README)


import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else PROJECT_DIR)
OUT = ROOT / "13_reanalysis_partA"
OUT.mkdir(exist_ok=True)

N_BOOT = 10_000
RNG_SEED = 20261213
EQUIV_MARGINS = [0.005, 0.010, 0.015, 0.020]

EVAL_INTERNAL = "Nagpur_internal_validation"
EVAL_STRICT = "Wardha_strict_20km"
EVAL_FULL = "Wardha_full"
EVAL_PROX = "Wardha_proximal_lt20km"
EXTERNALS = [EVAL_STRICT, EVAL_FULL, EVAL_PROX]
CLASS_NAMES = ["Tree_cover", "Cropland", "Built_up", "Open_land", "Permanent_water"]
METRICS = ["miou"] + [f"iou_{c}" for c in CLASS_NAMES]

# Patch-level spectral/texture descriptors used for feature-space comparisons
SPECTRAL_FEATURES = ([f"mean_B{b}" for b in (2, 3, 4, 8, 11, 12)] +
                     [f"std_B{b}" for b in (2, 3, 4, 8, 11, 12)] +
                     ["mean_ndvi", "std_ndvi", "mean_ndbi", "std_ndbi"])

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def p(*parts):
    return ROOT.joinpath(*parts)


def scheme_letter(s):
    return str(s).strip()[0].upper()


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
def load():
    runs = pd.read_csv(p("08_model_training", "step8_all_run_metrics.csv"))
    runs["S"] = runs["scheme"].map(scheme_letter)
    runs["fold"] = runs["experiment_id"].astype(int)
    runs["seed"] = runs["seed"].astype(int)

    splits = pd.read_csv(p("05_final_splits", "step5_primary_split_manifest.csv"))
    splits["S"] = splits["scheme"].map(scheme_letter)
    splits["fold"] = splits["experiment_id"].astype(int)
    splits["is_train"] = splits["role"].astype(str).str.lower().str.startswith("train")

    nmeta = pd.read_csv(p("02_patch_extraction", "nagpur", "nagpur_patch_metadata.csv"))
    wmeta = pd.read_csv(p("02_patch_extraction", "wardha", "wardha_patch_metadata.csv"))
    naud = pd.read_csv(p("07_training_preflight", "step7_nagpur_patch_data_audit.csv"))
    waud = pd.read_csv(p("07_training_preflight", "step7_wardha_patch_data_audit.csv"))
    wstrict = pd.read_csv(p("06_wardha_benchmark", "step6_wardha_strict20km_manifest.csv"))

    cls_cols = [f"class_{k}_pixels" for k in range(5)]
    nfeat = nmeta.merge(naud[["patch_id"] + cls_cols], on="patch_id", how="left")
    wfeat = wmeta.merge(waud[["patch_id"] + cls_cols], on="patch_id", how="left")

    missing = [c for c in SPECTRAL_FEATURES if c not in nfeat.columns]
    if missing:
        log(f"WARNING: feature columns missing from metadata: {missing}")
    sens_path = p("10_buffer_sensitivity", "model_training", "step10_all_run_metrics.csv")
    sens = pd.read_csv(sens_path) if sens_path.exists() else None
    return runs, splits, nfeat, wfeat, wstrict, sens


# --------------------------------------------------------------------------
# Hierarchical bootstrap helpers
# --------------------------------------------------------------------------
def to_matrix(df, value_col):
    """fold x seed matrix (folds may have unequal seeds -> NaN padded)."""
    m = df.pivot_table(index="fold", columns="seed", values=value_col, aggfunc="mean")
    return m.sort_index()


def hboot(mat, n_boot=N_BOOT, seed=RNG_SEED, stat=np.nanmean):
    """Resample folds with replacement, then seeds within each sampled fold."""
    rng = np.random.default_rng(seed)
    a = mat.to_numpy(dtype=float)
    nf, ns = a.shape
    fi = rng.integers(0, nf, size=(n_boot, nf))
    si = rng.integers(0, ns, size=(n_boot, nf, ns))
    sampled = a[fi[:, :, None], si]            # (n_boot, nf, ns)
    return stat(sampled.reshape(n_boot, -1), axis=1)


def summarise_boot(point, boots):
    return {
        "estimate": point,
        "ci95_low": np.nanpercentile(boots, 2.5),
        "ci95_high": np.nanpercentile(boots, 97.5),
        "ci90_low": np.nanpercentile(boots, 5),
        "ci90_high": np.nanpercentile(boots, 95),
        "boot_prob_gt_0": float(np.mean(boots > 0)),
    }


# --------------------------------------------------------------------------
# A1  accuracy of internal estimates
# --------------------------------------------------------------------------
def a1(runs):
    log("\n=== A1  Accuracy of internal performance estimates ===")
    internal = runs[runs.evaluation == EVAL_INTERNAL][["S", "fold", "seed", "miou"]]
    rows, per_run = [], []
    for ext in EXTERNALS:
        e = runs[runs.evaluation == ext][["S", "fold", "seed", "miou"]]
        m = internal.merge(e, on=["S", "fold", "seed"], suffixes=("_int", "_ext"))
        m["gap"] = m.miou_int - m.miou_ext
        m["abs_gap"] = m.gap.abs()
        m["sq_gap"] = m.gap ** 2
        m["external"] = ext
        per_run.append(m)
        for S, g in m.groupby("S"):
            bias = g.gap.mean()
            var = g.gap.var(ddof=0)
            fold_means = g.groupby("fold").gap.mean()
            rows.append({
                "external": ext, "scheme": S, "n_runs": len(g),
                "mean_gap_bias": bias, "sd_gap": g.gap.std(ddof=1),
                "MAE_gap": g.abs_gap.mean(), "RMSE_gap": np.sqrt(g.sq_gap.mean()),
                "bias_sq": bias ** 2, "variance": var,
                "pct_of_MSE_from_bias": 100 * bias ** 2 / max(g.sq_gap.mean(), 1e-12),
                "max_abs_gap": g.abs_gap.max(),
                "fold_level_MAE": fold_means.abs().mean(),
                "fold_level_RMSE": np.sqrt((fold_means ** 2).mean()),
            })
    summ = pd.DataFrame(rows)
    per_run = pd.concat(per_run, ignore_index=True)
    summ.to_csv(OUT / "A1_gap_accuracy_summary.csv", index=False)
    per_run.to_csv(OUT / "A1_gap_by_run.csv", index=False)
    log(summ[summ.external == EVAL_STRICT][["scheme", "mean_gap_bias", "sd_gap", "MAE_gap",
                                            "RMSE_gap", "pct_of_MSE_from_bias"]]
        .round(4).to_string(index=False))

    # Paired tests on squared and absolute error: B vs C, A vs B
    tests = []
    strict = per_run[per_run.external == EVAL_STRICT]
    for s1, s2 in [("B", "C"), ("A", "B"), ("A", "C")]:
        for col in ["sq_gap", "abs_gap"]:
            w = strict.pivot_table(index=["fold", "seed"], columns="S", values=col).reset_index()
            w["d"] = w[s1] - w[s2]
            mat = to_matrix(w, "d")
            b = hboot(mat)
            r = summarise_boot(w.d.mean(), b)
            r.update({"comparison": f"{s1}-{s2}", "error_measure": col,
                      "folds_where_first_larger": int((mat.mean(axis=1) > 0).sum())})
            tests.append(r)
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "A1_paired_error_tests.csv", index=False)
    log("\nPaired error comparisons on strict Wardha (positive = first scheme has larger error):")
    log(tests[["comparison", "error_measure", "estimate", "ci95_low", "ci95_high",
               "folds_where_first_larger"]].round(5).to_string(index=False))

    # Figure: internal vs external per run
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 5))
        cols = {"A": "#7f7f7f", "B": "#1f77b4", "C": "#d62728"}
        for S, g in strict.groupby("S"):
            ax.scatter(g.miou_ext, g.miou_int, s=28, label=f"Scheme {S}", color=cols.get(S),
                       alpha=0.85, edgecolor="white", linewidth=0.5)
        lo = min(strict.miou_ext.min(), strict.miou_int.min()) - 0.01
        hi = max(strict.miou_ext.max(), strict.miou_int.max()) + 0.01
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("Strict Wardha mIoU (external)")
        ax.set_ylabel("Internal Nagpur mIoU")
        ax.legend(frameon=False)
        ax.set_title("Per-run internal vs external mIoU")
        fig.tight_layout()
        fig.savefig(OUT / "A1_internal_vs_external_scatter.png", dpi=300)
        plt.close(fig)
    except Exception as ex:  # noqa: BLE001
        log(f"(figure skipped: {ex})")
    return per_run


# --------------------------------------------------------------------------
# A5 / A6  B-C contrast robustness and equivalence
# --------------------------------------------------------------------------
def a5_a6(runs):
    log("\n=== A5/A6  Paired B-C contrast: bootstrap, leave-one-fold-out, equivalence ===")
    bc = runs[runs.S.isin(["B", "C"])]
    out, lofo_rows, fold_rows = [], [], []
    for ev in [EVAL_INTERNAL] + EXTERNALS:
        for met in METRICS:
            if met not in bc.columns:
                continue
            w = (bc[bc.evaluation == ev]
                 .pivot_table(index=["fold", "seed"], columns="S", values=met).reset_index())
            if not {"B", "C"} <= set(w.columns):
                continue
            w["d"] = w["B"] - w["C"]
            mat = to_matrix(w, "d")
            boots = hboot(mat)
            r = summarise_boot(w.d.mean(), boots)
            fm = mat.mean(axis=1)
            r.update({"evaluation": ev, "metric": met, "n_runs": len(w), "n_folds": len(fm),
                      "folds_B_gt_C": int((fm > 0).sum())})
            # equivalence (TOST via bootstrap): equivalent at margin m if 90% CI within +-m
            for m_ in EQUIV_MARGINS:
                p_tost = max(np.mean(boots <= -m_), np.mean(boots >= m_))
                r[f"equiv_pm{m_:.3f}"] = bool(r["ci90_low"] > -m_ and r["ci90_high"] < m_)
                r[f"p_TOST_pm{m_:.3f}"] = p_tost
            r["smallest_equivalence_margin"] = max(abs(r["ci90_low"]), abs(r["ci90_high"]))
            out.append(r)

            for f in fm.index:
                fold_rows.append({"evaluation": ev, "metric": met, "fold": f,
                                  "fold_mean_B_minus_C": fm.loc[f],
                                  "seed_sd": mat.loc[f].std(ddof=1)})
                sub = mat.drop(index=f)
                b2 = hboot(sub, n_boot=4000)
                lofo_rows.append({"evaluation": ev, "metric": met, "dropped_fold": f,
                                  "mean_B_minus_C": np.nanmean(sub.to_numpy()),
                                  "ci95_low": np.percentile(b2, 2.5),
                                  "ci95_high": np.percentile(b2, 97.5)})
    res = pd.DataFrame(out)
    lofo = pd.DataFrame(lofo_rows)
    folds = pd.DataFrame(fold_rows)
    res.to_csv(OUT / "A5_A6_B_minus_C_contrasts.csv", index=False)
    lofo.to_csv(OUT / "A5_leave_one_fold_out.csv", index=False)
    folds.to_csv(OUT / "A5_per_fold_contrasts.csv", index=False)

    show = res[res.metric == "miou"][["evaluation", "estimate", "ci95_low", "ci95_high",
                                      "ci90_low", "ci90_high", "folds_B_gt_C",
                                      "smallest_equivalence_margin"]]
    log(show.round(4).to_string(index=False))
    log("\nLeave-one-fold-out, mIoU:")
    lm = lofo[lofo.metric == "miou"].copy()
    for ev, g in lm.groupby("evaluation"):
        log(f"  {ev}: mean B-C ranges {g.mean_B_minus_C.min():+.4f} to {g.mean_B_minus_C.max():+.4f}; "
            f"CI excludes 0 in {int(((g.ci95_low > 0) | (g.ci95_high < 0)).sum())}/{len(g)} drops")
    s = res[(res.metric == "miou") & (res.evaluation == EVAL_STRICT)]
    if len(s):
        s = s.iloc[0]
        log("\nEquivalence on strict Wardha (90% CI inside +-margin):")
        for m_ in EQUIV_MARGINS:
            log(f"  +-{m_:.3f} mIoU: {'EQUIVALENT' if s[f'equiv_pm{m_:.3f}'] else 'not shown'} "
                f"(bootstrap TOST p = {s[f'p_TOST_pm{m_:.3f}']:.3f})")
        log(f"  Smallest margin supported by current data: +-{s.smallest_equivalence_margin:.4f}")

    # Document the bootstrap so it can be pasted into Methods
    (OUT / "A5_bootstrap_procedure.txt").write_text(
        "Hierarchical bootstrap used in 13_reanalysis_partA.py\n"
        f"- Unit of analysis: paired difference d(f,s) = metric_B(f,s) - metric_C(f,s), "
        "for spatial fold f and training seed s.\n"
        "- Level 1: the 5 spatial folds are resampled with replacement.\n"
        "- Level 2: within each resampled fold, its 3 seeds are resampled with replacement.\n"
        "- Statistic: mean of all resampled d values.\n"
        f"- Iterations: {N_BOOT}; RNG seed {RNG_SEED}; percentile intervals (95% and 90%).\n"
        "- Rationale: folds are the independent spatial units; seeds are nested within folds. "
        "Resampling folds propagates the dependence created by overlapping training data "
        "across folds and by the shared Wardha evaluation set into the interval.\n"
        "- Equivalence: two one-sided tests via the bootstrap distribution; "
        "equivalence at margin m is declared when the 90% interval lies inside (-m, +m).\n"
        "CHECK: compare with the procedure in 09_statistical_analysis.py and use whichever "
        "matches what is reported in the paper.\n", encoding="utf-8")
    return res


# --------------------------------------------------------------------------
# Feature-space tools
# --------------------------------------------------------------------------
def class_fractions(df):
    cols = [f"class_{k}_pixels" for k in range(5)]
    tot = df[cols].sum()
    return (tot / tot.sum()).to_numpy()


def jsd(p_, q_):
    p_ = np.asarray(p_, float) + 1e-12
    q_ = np.asarray(q_, float) + 1e-12
    p_, q_ = p_ / p_.sum(), q_ / q_.sum()
    m = 0.5 * (p_ + q_)
    kl = lambda a, b: np.sum(a * np.log2(a / b))  # noqa: E731
    return 0.5 * kl(p_, m) + 0.5 * kl(q_, m)


def wasserstein_1d(a, b):
    try:
        from scipy.stats import wasserstein_distance
        return wasserstein_distance(a, b)
    except ImportError:
        qs = np.linspace(0, 1, 201)
        return np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs)))


def pairwise(a, b):
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.clip(d2, 0, None))


def energy_distance(x, y):
    return 2 * pairwise(x, y).mean() - pairwise(x, x).mean() - pairwise(y, y).mean()


def standardise(train, *others):
    mu, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    return [(train - mu) / sd] + [(o - mu) / sd for o in others]


def dissimilarity(train_X, new_X):
    """DI after Meyer & Pebesma (2021), equal feature weights.
    DI_k = (min distance from new point k to training data) / (mean pairwise
    distance within training data). The threshold follows the CAST convention
    (upper whisker of training DI), computed here with nearest-neighbour
    distances inside the training set (an approximation of the CV-based
    version in CAST::aoa)."""
    tr, nx = standardise(train_X, new_X)
    dtt = pairwise(tr, tr)
    n = len(tr)
    dbar = dtt[np.triu_indices(n, 1)].mean()
    np.fill_diagonal(dtt, np.inf)
    di_train = dtt.min(1) / dbar
    q1, q3 = np.percentile(di_train, [25, 75])
    thresh = q3 + 1.5 * (q3 - q1)
    di_new = pairwise(nx, tr).min(1) / dbar
    return di_new, thresh


# --------------------------------------------------------------------------
# A3  training distributions under B vs C
# --------------------------------------------------------------------------
def a3_a4(splits, nfeat, wfeat, wstrict, runs):
    log("\n=== A3  Training-set change between Scheme B and Scheme C ===")
    feats = [c for c in SPECTRAL_FEATURES if c in nfeat.columns]
    nf = nfeat.set_index("patch_id")
    wf = wfeat.set_index("patch_id")
    w_strict_ids = wstrict.patch_id.astype(int).tolist()
    W = wf.loc[w_strict_ids]
    W_X = W[feats].to_numpy(float)
    w_comp = class_fractions(W)

    rows, shift_rows, swap_rows, fold_rows = [], [], [], []
    for fold in sorted(splits.fold.unique()):
        sub = splits[splits.fold == fold]
        val_ids = sub[(sub.S == "B") & (~sub.is_train)].patch_id.astype(int).tolist()
        V = nf.loc[val_ids]
        V_X = V[feats].to_numpy(float)
        v_comp = class_fractions(V)
        tr = {}
        for S in ["A", "B", "C"]:
            ids = sub[(sub.S == S) & (sub.is_train)].patch_id.astype(int).tolist()
            tr[S] = nf.loc[ids]
        a_val_ids = sub[(sub.S == "A") & (~sub.is_train)].patch_id.astype(int).tolist()
        A_val = nf.loc[a_val_ids]

        for S in ["B", "C"]:
            T = tr[S]
            T_X = T[feats].to_numpy(float)
            t_comp = class_fractions(T)
            di_val, thr = dissimilarity(T_X, V_X)
            di_w, _ = dissimilarity(T_X, W_X)
            Tz, Vz, Wz = standardise(T_X, V_X, W_X)
            rec = {"fold": fold, "scheme": S, "n_train": len(T), "n_val": len(V),
                   "JSD_class_train_vs_val": jsd(t_comp, v_comp),
                   "JSD_class_train_vs_wardha_strict": jsd(t_comp, w_comp),
                   "energy_dist_train_vs_val": energy_distance(Tz, Vz),
                   "energy_dist_train_vs_wardha_strict": energy_distance(Tz, Wz),
                   "DI_val_mean": di_val.mean(), "DI_val_median": np.median(di_val),
                   "DI_val_q90": np.percentile(di_val, 90),
                   "pct_val_outside_AOA": 100 * np.mean(di_val > thr),
                   "DI_wardha_mean": di_w.mean(),
                   "pct_wardha_outside_AOA": 100 * np.mean(di_w > thr),
                   "AOA_threshold": thr}
            for k, c in enumerate(CLASS_NAMES):
                rec[f"train_frac_{c}"] = t_comp[k]
            rows.append(rec)

        # per-feature shift of C relative to B training
        for ftr in feats:
            b = tr["B"][ftr].to_numpy(float)
            c = tr["C"][ftr].to_numpy(float)
            v = V[ftr].to_numpy(float)
            pooled = np.sqrt((b.var(ddof=1) + c.var(ddof=1)) / 2) or 1
            shift_rows.append({"fold": fold, "feature": ftr,
                               "SMD_C_minus_B": (c.mean() - b.mean()) / pooled,
                               "W1_B_to_val": wasserstein_1d(b, v),
                               "W1_C_to_val": wasserstein_1d(c, v)})

        # patches removed by the buffer vs patches that replaced them
        b_ids = set(tr["B"].index); c_ids = set(tr["C"].index)
        removed = nf.loc[sorted(b_ids - c_ids)]
        added = nf.loc[sorted(c_ids - b_ids)]
        if len(removed) and len(added):
            Vz_ref = standardise(nf[feats].to_numpy(float), V_X, removed[feats].to_numpy(float),
                                 added[feats].to_numpy(float))
            _, Vz, Rz, Az = Vz_ref
            d_removed = pairwise(Vz, Rz).min(1).mean()
            d_added = pairwise(Vz, Az).min(1).mean()
            r_comp, a_comp = class_fractions(removed), class_fractions(added)
            rec = {"fold": fold, "n_removed_by_buffer": len(removed), "n_added": len(added),
                   "mean_nn_feature_dist_val_to_removed": d_removed,
                   "mean_nn_feature_dist_val_to_added": d_added,
                   "JSD_removed_vs_val": jsd(r_comp, v_comp),
                   "JSD_added_vs_val": jsd(a_comp, v_comp)}
            for k, c in enumerate(CLASS_NAMES):
                rec[f"removed_frac_{c}"] = r_comp[k]
                rec[f"added_frac_{c}"] = a_comp[k]
                rec[f"val_frac_{c}"] = v_comp[k]
            swap_rows.append(rec)

        # A4 fold descriptors
        A_Xtr = tr["A"][feats].to_numpy(float)
        di_A, _ = dissimilarity(A_Xtr, A_val[feats].to_numpy(float))
        fr = {"fold": fold, "n_val": len(V),
              "JSD_val_vs_wardha_strict": jsd(v_comp, w_comp),
              "JSD_val_vs_all_nagpur": jsd(v_comp, class_fractions(nf)),
              "JSD_randomval_vs_wardha_strict": jsd(class_fractions(A_val), w_comp),
              "DI_randomval_vs_trainA_mean": di_A.mean()}
        Vz2, Wz2 = standardise(V_X, W_X)
        fr["energy_dist_val_vs_wardha_strict"] = energy_distance(Vz2, Wz2)
        for k, c in enumerate(CLASS_NAMES):
            fr[f"val_frac_{c}"] = v_comp[k]
        fold_rows.append(fr)

    a3 = pd.DataFrame(rows)
    shifts = pd.DataFrame(shift_rows)
    swaps = pd.DataFrame(swap_rows)
    a3.to_csv(OUT / "A3_training_set_B_vs_C_by_fold.csv", index=False)
    shifts.to_csv(OUT / "A3_feature_shift_by_fold.csv", index=False)
    swaps.to_csv(OUT / "A3_removed_vs_added_patches.csv", index=False)

    piv = a3.pivot(index="fold", columns="scheme",
                   values=["DI_val_mean", "pct_val_outside_AOA", "energy_dist_train_vs_val",
                           "JSD_class_train_vs_val"])
    log("Validation-fold dissimilarity to its training set (B vs C):")
    log(piv.round(4).to_string())
    if len(swaps):
        log("\nPatches removed by the 20-km buffer vs their replacements "
            "(smaller distance/JSD = more similar to the validation fold):")
        log(swaps[["fold", "n_removed_by_buffer", "mean_nn_feature_dist_val_to_removed",
                   "mean_nn_feature_dist_val_to_added", "JSD_removed_vs_val",
                   "JSD_added_vs_val"]].round(4).to_string(index=False))
    log("\nLargest standardised feature shifts (C - B training), averaged over folds:")
    log(shifts.groupby("feature").SMD_C_minus_B.mean().sort_values(key=np.abs, ascending=False)
        .head(6).round(3).to_string())

    # ---------------- A4 ----------------
    log("\n=== A4  Fold difficulty and representativeness ===")
    folds = pd.DataFrame(fold_rows)
    perf = (runs.pivot_table(index=["fold", "S"], columns="evaluation", values="miou")
            .reset_index())
    perf["gap_strict"] = perf[EVAL_INTERNAL] - perf[EVAL_STRICT]
    pw = perf.pivot(index="fold", columns="S", values=[EVAL_INTERNAL, "gap_strict"])
    pw.columns = [f"{'internal_miou' if a == EVAL_INTERNAL else 'gap'}_{b}" for a, b in pw.columns]
    folds = folds.merge(pw.reset_index(), on="fold", how="left")
    di = a3.pivot(index="fold", columns="scheme", values="DI_val_mean")
    di.columns = [f"DI_val_vs_train_{c}" for c in di.columns]
    folds = folds.merge(di.reset_index(), on="fold", how="left")
    folds.to_csv(OUT / "A4_fold_descriptors.csv", index=False)
    log(folds[["fold", "n_val", "JSD_val_vs_wardha_strict", "energy_dist_val_vs_wardha_strict",
               "DI_val_vs_train_B", "internal_miou_B", "gap_B", "gap_C"]]
        .round(4).to_string(index=False))

    # Spearman across 5 folds (descriptive only)
    cors = []
    for x in ["DI_val_vs_train_B", "JSD_val_vs_wardha_strict", "energy_dist_val_vs_wardha_strict",
              "val_frac_Built_up", "val_frac_Open_land"]:
        for y in ["internal_miou_B", "gap_B", "gap_C"]:
            if x in folds and y in folds:
                cors.append({"x": x, "y": y,
                             "spearman_rho_5_folds": folds[[x, y]].rank().corr().iloc[0, 1]})
    pd.DataFrame(cors).to_csv(OUT / "A4_fold_level_spearman.csv", index=False)
    log("\n(Spearman correlations across 5 folds saved; treat as descriptive only.)")
    return a3, folds


# --------------------------------------------------------------------------
def sensitivity_note(sens):
    if sens is None:
        return
    seeds = sorted(sens.seed.unique().tolist())
    dists = sorted(sens.buffer_km.unique().tolist())
    log("\n=== Sensitivity runs found ===")
    log(f"Distances: {dists}; seeds: {seeds}. "
        "Additional seeds and shorter distances (2, 5, 8 km) need new training (Part B1).")


def main():
    log(f"Project folder: {ROOT}")
    runs, splits, nfeat, wfeat, wstrict, sens = load()
    log(f"Runs: {runs.groupby('S').size().div(4).astype(int).to_dict()} models per scheme "
        f"(folds {sorted(int(x) for x in runs.fold.unique())}, "
        f"seeds {sorted(int(x) for x in runs.seed.unique())})")
    a1(runs)
    a5_a6(runs)
    a3_a4(splits, nfeat, wfeat, wstrict, runs)
    sensitivity_note(sens)
    (OUT / "summary_partA.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nAll outputs written to: {OUT}")


if __name__ == "__main__":
    main()
