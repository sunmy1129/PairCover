"""Expression-only scores. No molecular label is consulted before evaluation."""

import numpy as np
from scipy.stats import rankdata


def adjusted(s, fraction=0.05):
    """Subtract mean of the two local top-neighbor baselines (scaled CSLS)."""
    a = np.asarray(s, dtype=float)
    if (
        a.ndim != 2
        or len(a) < 3
        or len(a) != a.shape[1]
        or not np.isfinite(a).all()
        or not 0 < fraction <= 1
        or not np.allclose(a, a.T)
    ):
        raise ValueError("Expected a finite symmetric matrix and a valid fraction")
    k = int(np.ceil(fraction * (len(s) - 1)))
    b = a.copy()
    np.fill_diagonal(b, -np.inf)
    offsets = np.partition(b, -k, axis=1)[:, -k:].mean(1)
    score = a - (offsets[:, None] + offsets) / 2
    np.fill_diagonal(score, 0)
    return score


def mutual(s):
    b = np.array(s, float, copy=True)
    np.fill_diagonal(b, -np.inf)
    r = rankdata(-b, axis=1)
    return -np.sqrt(r * r.T)
