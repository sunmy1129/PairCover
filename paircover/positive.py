"""Exploratory tissue-neutral signed coexpression cover for protein co-complex recovery."""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from . import Config, _unit, initialize, optimize, shared


@dataclass
class PositiveFit:
    cover: np.ndarray
    seed: np.ndarray
    status: str
    trace: tuple


def signed(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or min(x.shape) < 8 or not np.isfinite(x).all():
        raise ValueError("Use a finite genes x samples matrix")
    u = _unit(x)
    v = _unit(ndtri((rankdata(x, axis=1) - 0.5) / x.shape[1]))
    q = (u @ u.T + v @ v.T) * 0.5
    np.fill_diagonal(q, 0.0)
    return q


def project(q, power=1.0, memberships=2):
    q = np.maximum(q, 0.0)
    if (
        q.ndim != 2
        or len(q) < 8
        or q.shape[1] != len(q)
        or not np.isfinite(q).all()
        or not np.allclose(q, q.T)
    ):
        raise ValueError("Check the signed similarity matrix")
    cfg = Config(power=power, max_memberships=memberships, spectral=False)
    seed, _ = initialize(q, cfg)
    z = shared(seed)
    if not z.any() or z.sum() == len(q) * (len(q) - 1):
        empty = np.zeros((len(q), 0), bool)
        return PositiveFit(empty, empty, "no_informative_seed", ())
    m, trace, moves, *_ = optimize(q**power, seed, cfg)
    return PositiveFit(
        m, seed, "converged" if moves and not moves[-1] else "sweep_limit", tuple(trace)
    )


def discover(source, references):
    refs = list(references)
    if len(refs) < 2 or any(len(x) != len(source) for x in refs):
        raise ValueError(
            "Use at least two gene-aligned studies in addition to the source"
        )
    total = signed(source)
    for x in refs:
        total += signed(x)
    return project(total / (1 + len(refs)))
