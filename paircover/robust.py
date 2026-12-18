"""Exploratory high-leverage adjustment, designed after the first five test directions."""

from dataclasses import replace
import numpy as np
from . import Config, discover, _unit


def adjust(x):
    """Flag a sample with both high aggregate energy and an extreme first PC score."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 8 or not np.isfinite(x).all():
        raise ValueError(
            "Require a finite expression panel with at least 8 genes and 8 samples"
        )
    z = _unit(x) * np.sqrt(x.shape[1])
    v = np.linalg.svd(z, full_matrices=False)[2][0]
    rms = np.sqrt(np.mean(z * z, axis=0))
    relative = rms / max(float(np.median(rms)), 1e-12)
    score = np.abs(v) * np.sqrt(x.shape[1])
    flag = (relative > 2) & (score > 3)
    info = dict(
        pc_removed=bool(flag.any()),
        extreme_samples=int(flag.sum()),
        max_relative_rms=float(relative.max()),
        max_abs_pc_z=float(score.max()),
    )
    if flag.any():
        residual = z - (z @ v[:, None]) * v[None, :]
        if np.linalg.norm(residual, axis=1).min() > 1.0e-9:
            return residual, info
        info["pc_removed"] = False
    return x, info


def robust(x, cfg=Config()):
    adjusted, info = adjust(x)
    return discover(adjusted, replace(cfg, power=2.0)), info
