"""Edge-to-edge distances between rectangular patch footprints."""
import numpy as np


def rect_min_edge_km(a, b, chunk=256, units_per_km=1000.0):
    """Minimum edge-to-edge distance from each rectangle in ``a`` to the
    nearest rectangle in ``b``.

    Parameters
    ----------
    a, b : array-like, shape (n, 4) and (m, 4)
        Footprints as (left, bottom, right, top) in a projected CRS.
    units_per_km : float
        Map units per kilometre (1000 for metres).

    Returns
    -------
    numpy.ndarray, shape (n,)
        Distance in km; 0 where rectangles touch or overlap.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    out = np.empty(len(a))
    for i0 in range(0, len(a), chunk):
        A = a[i0:i0 + chunk, None, :]
        dx = np.maximum(0, np.maximum(b[None, :, 0] - A[..., 2], A[..., 0] - b[None, :, 2]))
        dy = np.maximum(0, np.maximum(b[None, :, 1] - A[..., 3], A[..., 1] - b[None, :, 3]))
        out[i0:i0 + chunk] = np.hypot(dx, dy).min(1) / units_per_km
    return out
