"""Fast unit tests (a few seconds):  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bufferdecomp import (rect_min_edge_km, match_composition, class_fractions,
                          build_fold_designs, kmeans_folds, hierarchical_bootstrap,
                          paired_contrast, equivalence_test, empirical_variogram,
                          fit_exponential)


def toy(n=12, size=1000.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for j in range(n):
            built = 50 + int(200 * np.exp(-((i - n / 2) ** 2 + (j - n / 2) ** 2) / 8))
            rows.append({"patch_id": f"{i}_{j}", "left": j * size, "bottom": i * size,
                         "right": (j + 1) * size, "top": (i + 1) * size,
                         "c0": int(rng.integers(100, 300)), "c1": int(rng.integers(10, 50)),
                         "c2": built})
    m = pd.DataFrame(rows).set_index("patch_id")
    m["fold"] = kmeans_folds(np.c_[(m.left + m.right) / 2, (m.bottom + m.top) / 2], k=4, seed=1)
    return m


def test_edge_distance():
    a = np.array([[0, 0, 1000, 1000]])
    b = np.array([[3000, 0, 4000, 1000], [1000, 0, 2000, 1000]])
    assert rect_min_edge_km(a, b)[0] == 0.0             # touching
    assert np.isclose(rect_min_edge_km(a, b[:1])[0], 2.0)


def test_match_composition_keeps_size_and_moves_towards_target():
    m = toy()
    counts = m[["c0", "c1", "c2"]]
    ids = m.index.tolist()
    start, pool = ids[:40], ids
    target = class_fractions(counts, ids[-40:])
    sel, frac, hist = match_composition(start, pool, counts, target)
    assert len(sel) == len(start) and len(set(sel)) == len(sel)
    assert np.abs(frac - target).sum() <= np.abs(class_fractions(counts, start) - target).sum()
    assert all(np.diff(hist) <= 1e-12)


def test_fold_designs():
    m = toy()
    counts = m[["c0", "c1", "c2"]]
    d, qa = build_fold_designs(m, counts, fold=0, n_train=40, buffer_km=2.0, seed=3)
    n = {s: len(v["train"]) for s, v in d.items()}
    assert len(set(n.values())) == 1
    assert d["B"]["val"] == d["C"]["val"] == d["E"]["val"]
    geom = m[["left", "bottom", "right", "top"]]
    assert rect_min_edge_km(geom.loc[d["C"]["train"]], geom.loc[d["C"]["val"]]).min() >= 2.0
    assert qa["near_share_E"] == qa["near_share_B"]
    assert not set(d["B"]["train"]) & set(d["B"]["val"])


def test_bootstrap_and_tost():
    rng = np.random.default_rng(0)
    runs = pd.DataFrame([{"scheme": s, "fold": f, "seed": k,
                          "miou": 0.6 + (0.02 if s == "B" else 0) + rng.normal(0, 0.003)}
                         for s in "BC" for f in range(5) for k in range(3)])
    r, boots = paired_contrast(runs, "B", "C", n_boot=500, rng=1)
    assert 0.01 < r["estimate"] < 0.03 and r["ci95_low"] > 0 and r["folds_positive"] == 5
    eq, p, margin = equivalence_test(boots - r["estimate"], margin=0.01)
    assert eq and margin < 0.01
    b = hierarchical_bootstrap(runs[runs.scheme == "B"], "miou", n_boot=200, rng=2)
    assert b.shape == (200,)


def test_variogram_fit():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 40000, (300, 2))
    centres = rng.uniform(0, 40000, (25, 2))
    d = np.sqrt(((xy[:, None] - centres[None]) ** 2).sum(-1))
    z = (np.exp(-d / 5000) * rng.normal(0, 1, 25)).sum(1) + 0.05 * rng.standard_normal(300)
    vg = empirical_variogram(xy, z, max_lag_km=30, step_km=2)
    fit = fit_exponential(vg)
    assert len(vg) > 5 and np.isfinite(fit["effective_range_km"])
