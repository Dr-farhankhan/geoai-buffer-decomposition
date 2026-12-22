"""Empirical semivariogram and weighted exponential fit, used for the
spatial structure of out-of-fold prediction errors."""
import numpy as np
import pandas as pd


def empirical_variogram(xy, z, max_lag_km=40.0, step_km=2.0, min_pairs=30,
                        units_per_km=1000.0):
    """Binned semivariance of values ``z`` at coordinates ``xy`` (map units)."""
    xy = np.asarray(xy, float)
    z = np.asarray(z, float)
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) / units_per_km
    iu = np.triu_indices(len(z), 1)
    d, sq = d[iu], 0.5 * (z[:, None] - z[None])[iu] ** 2
    rows = []
    for lo in np.arange(0, max_lag_km, step_km):
        m = (d > lo) & (d <= lo + step_km)
        if m.sum() >= min_pairs:
            rows.append({"lag_mean_km": d[m].mean(), "n_pairs": int(m.sum()),
                         "semivariance": sq[m].mean()})
    return pd.DataFrame(rows)


def fit_exponential(vg, a_max_km=60.0, n_grid=600):
    """Pair-weighted least-squares fit of nugget + sill * (1 - exp(-3h/a)).
    Returns the effective range a (km) and the nugget ratio. A negative
    nugget is not allowed: the fit then falls back to nugget = 0."""
    h = vg.lag_mean_km.to_numpy()
    g = vg.semivariance.to_numpy()
    w = np.sqrt(vg.n_pairs.to_numpy())
    best = None
    for a in np.linspace(0.5, a_max_km, n_grid):
        X = np.column_stack([np.ones_like(h), 1 - np.exp(-3 * h / a)])
        c, *_ = np.linalg.lstsq(X * w[:, None], g * w, rcond=None)
        if c[0] < 0:          # negative nugget: refit with the nugget fixed at zero
            s1, *_ = np.linalg.lstsq(X[:, 1:] * w[:, None], g * w, rcond=None)
            c = np.array([0.0, s1[0]])
        if c[1] <= 0:
            continue
        sse = ((w * (g - X @ c)) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, a, c[0], c[1])
    if best is None:
        return {"effective_range_km": np.nan, "nugget_ratio": np.nan, "at_search_limit": False}
    return {"effective_range_km": best[1], "nugget_ratio": best[2] / (best[2] + best[3]),
            "at_search_limit": bool(best[1] >= a_max_km - 0.1)}
