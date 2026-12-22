"""Construction of the validation designs used in the paper.

Scheme A  random split (same validation size and training size N)
Scheme B  spatial block (k-means fold), no buffer, N training patches
Scheme C  spatial block with an edge-to-edge buffer, N training patches
Scheme D  buffered block whose class composition is matched towards B
Scheme E  unbuffered block whose class composition is matched to C,
          with swaps restricted to distance bands so that E keeps B's
          share of training patches near the validation fold

With validation geography and N held fixed:
    B - E = composition effect      E - C = proximity effect
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .geometry import rect_min_edge_km


def kmeans_folds(centers, k=5, seed=42, n_init=10):
    """Spatial folds by k-means clustering of patch centre coordinates."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    return km.fit_predict(np.asarray(centers, float))


def eligible_after_buffer(cand_ids, geom, val_ids, buffer_km):
    """Candidate patches whose footprint is at least ``buffer_km`` (edge to
    edge) from every validation patch. ``geom`` is a DataFrame indexed by
    patch id with columns left, bottom, right, top."""
    d = rect_min_edge_km(geom.loc[cand_ids].to_numpy(float),
                         geom.loc[val_ids].to_numpy(float))
    return [p for p, dd in zip(cand_ids, d) if dd >= buffer_km], d


def class_fractions(counts, ids):
    """Pooled class fractions of the pixels in patches ``ids``."""
    tot = counts.loc[ids].to_numpy(float).sum(0)
    return tot / tot.sum()


def match_composition(start_ids, pool_ids, counts, target_frac, band=None,
                      max_swaps=2000, tol=0.001):
    """Greedy best-swap search used for Schemes D and E.

    One selected patch is exchanged for one pool patch per step, choosing the
    swap that most reduces the squared distance between the pooled class
    fractions of the selection and ``target_frac``. The selection size never
    changes. If ``band`` (dict patch id -> band label) is given, swaps are
    allowed only between patches in the same band, which keeps the distance
    profile of the starting set.

    Returns (selected ids, achieved fractions, objective history).
    """
    target_frac = np.asarray(target_frac, float)
    sel = list(start_ids)
    chosen = set(sel)
    avail = [p for p in pool_ids if p not in chosen]
    history = []
    if not avail:
        return sel, class_fractions(counts, sel), history
    bs = ba = None
    for _ in range(max_swaps):
        S = counts.loc[sel].to_numpy(float)
        A = counts.loc[avail].to_numpy(float)
        tot = S.sum(0)
        cur_frac = tot / tot.sum()
        cur = ((cur_frac - target_frac) ** 2).sum()
        history.append(cur)
        if np.abs(cur_frac - target_frac).max() <= tol:
            break
        new = tot[None, None, :] - S[:, None, :] + A[None, :, :]
        frac = new / new.sum(-1, keepdims=True)
        obj = ((frac - target_frac) ** 2).sum(-1)
        if band is not None:
            bs = np.array([band[p] for p in sel])
            ba = np.array([band[p] for p in avail])
            obj = np.where(bs[:, None] == ba[None, :], obj, np.inf)
        i, j = np.unravel_index(np.argmin(obj), obj.shape)
        if not np.isfinite(obj[i, j]) or obj[i, j] >= cur - 1e-12:
            break
        sel[i], avail[j] = avail[j], sel[i]
    return sel, class_fractions(counts, sel), history


def build_fold_designs(meta, counts, fold, n_train, buffer_km=20.0, seed=0):
    """Training and validation patch ids of Schemes A-E for one fold.

    Parameters
    ----------
    meta : DataFrame indexed by patch id with columns ``fold``, ``left``,
        ``bottom``, ``right``, ``top``.
    counts : DataFrame indexed by patch id, one column of pixel counts per class.
    fold : the validation fold label.
    n_train : training-set size N, identical for every scheme.
    buffer_km : edge-to-edge buffer for Schemes C and D.

    Returns
    -------
    designs : dict scheme -> {"train": [...], "val": [...]}
    qa : dict of diagnostics (pool sizes, class fractions, near-share).
    """
    rng = np.random.default_rng(seed)
    geom = meta[["left", "bottom", "right", "top"]]
    val = meta.index[meta.fold == fold].tolist()
    cand = meta.index[meta.fold != fold].tolist()
    if len(cand) < n_train:
        raise ValueError("fewer candidate patches than n_train")

    eligible, dist = eligible_after_buffer(cand, geom, val, buffer_km)
    band = {p: int(d >= buffer_km) for p, d in zip(cand, dist)}

    b_train = list(rng.choice(cand, n_train, replace=False))
    if len(eligible) < n_train:
        raise ValueError(f"buffered pool ({len(eligible)}) smaller than n_train; "
                         "reduce n_train or the buffer")
    c_train = list(rng.choice(eligible, n_train, replace=False))

    f_b = class_fractions(counts, b_train)
    f_c = class_fractions(counts, c_train)
    e_train, f_e, _ = match_composition(b_train, cand, counts, f_c, band=band)
    if len(eligible) > n_train:
        d_train, f_d, _ = match_composition(c_train, eligible, counts, f_b)
    else:   # buffered pool used completely: D cannot differ from C
        d_train, f_d = None, None

    allid = meta.index.to_numpy()
    perm = rng.permutation(allid)
    a_val = list(perm[:len(val)])
    a_train = list(perm[len(val):len(val) + n_train])

    designs = {"A": {"train": a_train, "val": a_val},
               "B": {"train": b_train, "val": val},
               "C": {"train": c_train, "val": val},
               "E": {"train": e_train, "val": val}}
    if d_train is not None:
        designs["D"] = {"train": d_train, "val": val}
    near = lambda ids: float(np.mean([band[p] == 0 for p in ids]))
    qa = {"fold": fold, "n_val": len(val), "n_candidates": len(cand),
          "n_eligible_after_buffer": len(eligible),
          "frac_B": f_b, "frac_C": f_c, "frac_E": f_e, "frac_D": f_d,
          "near_share_B": near(b_train), "near_share_E": near(e_train),
          "near_share_C": near(c_train)}
    return designs, qa
