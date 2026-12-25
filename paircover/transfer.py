"""Centering utilities shared by the reliability experiments."""

import numpy as np


def unit(x):
    z = np.asarray(x, float)
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("Expected a finite vector")
    z = z - z.mean()
    norm = np.linalg.norm(z)
    if norm < 1e-12:
        raise ValueError("No pair contrast")
    return z / norm


def center_columns(x):
    x = x - x.mean(0)
    norm = np.linalg.norm(x, axis=0)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)
