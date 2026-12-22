"""Hierarchical bootstrap and equivalence testing over folds and seeds."""
import numpy as np
import pandas as pd


def hierarchical_bootstrap(df, value, fold_col="fold", n_boot=10000, rng=None):
    """Bootstrap distribution of the mean of ``value``: resample folds with
    replacement, then runs (seeds) with replacement within each sampled fold."""
    rng = np.random.default_rng(rng)
    folds = sorted(df[fold_col].unique())
    by = {f: df.loc[df[fold_col] == f, value].to_numpy(float) for f in folds}
    out = np.empty(n_boot)
    for i in range(n_boot):
        picks = rng.choice(len(folds), len(folds))
        vals = [rng.choice(by[folds[k]], len(by[folds[k]])) for k in picks]
        out[i] = np.concatenate(vals).mean()
    return out


def paired_contrast(runs, a, b, value="miou", scheme_col="scheme",
                    fold_col="fold", seed_col="seed", n_boot=10000, rng=None):
    """Paired difference a - b over matching (fold, seed) runs, with a
    hierarchical-bootstrap 95% and 90% interval and the number of folds whose
    mean difference is positive."""
    w = runs.pivot_table(index=[fold_col, seed_col], columns=scheme_col,
                         values=value).reset_index().dropna(subset=[a, b])
    w["d"] = w[a] - w[b]
    boots = hierarchical_bootstrap(w, "d", fold_col, n_boot, rng)
    return {"contrast": f"{a}-{b}", "n_pairs": len(w), "estimate": w.d.mean(),
            "ci95_low": np.percentile(boots, 2.5), "ci95_high": np.percentile(boots, 97.5),
            "ci90_low": np.percentile(boots, 5), "ci90_high": np.percentile(boots, 95),
            "folds_positive": int((w.groupby(fold_col).d.mean() > 0).sum()),
            "n_folds": int(w[fold_col].nunique())}, boots


def equivalence_test(boots, margin):
    """Bootstrap two one-sided tests (TOST): equivalence within +/- margin
    holds when the 90% interval lies inside (-margin, margin).

    Returns (equivalent, p_tost, smallest supported margin)."""
    lo, hi = np.percentile(boots, [5, 95])
    p = max(np.mean(boots <= -margin), np.mean(boots >= margin))
    return bool(-margin < lo and hi < margin), float(p), float(max(abs(lo), abs(hi)))
