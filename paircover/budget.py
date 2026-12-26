"""Budget-matched gene-pair ranking. No target expression is required."""

from pathlib import Path
import json
import numpy as np
from . import multirank as m
from .matched import constrained_order

WEIGHTS = (0.125, 0.375, 0.5)
I, J = m.I, m.J


def load():
    return json.loads(Path(__file__).with_name("budget.json").read_text())


def scores(ridge, fixed, first, second, k=None, params=WEIGHTS):
    """Compare only within the two strata. The anchor is the feasible fixed list."""
    x = np.asarray([ridge, fixed, first, second], dtype=float)
    if x.ndim != 2 or x.shape[1] < 200 or not np.isfinite(x).all():
        raise ValueError("Expected four finite vectors with at least 200 entries")
    r, c, a, b = x
    if np.any(x[2:] < 0) or np.any(x[2:] > 1):
        raise ValueError("Invalid probabilities")
    base = np.argsort(-r, kind="stable")[:100]
    unconstrained = np.argsort(-c, kind="stable")[:100]
    if k is None:
        k = int(np.count_nonzero(~np.isin(unconstrained, base)))
    anchor = constrained_order(c, base, k)
    if set(anchor) != set(unconstrained) and len(set(unconstrained) - set(base)) == k:
        raise RuntimeError("Unexpected fixed baseline")
    old = np.isin(np.arange(len(r)), base)
    keep = np.isin(np.arange(len(r)), anchor)
    q = (a + b) / 2
    left, right, rho = params
    if not (0 <= left <= 1 and 0 <= right <= 1 and np.isfinite(rho) and rho >= 0):
        raise ValueError("Invalid weights")
    alpha = np.where(old, left, right)
    center = (1 - alpha) * m.standard(q) + alpha * m.standard(c)
    radius = rho * (1 - alpha) * abs(a - b) / (2 * max(0.01, q.std(ddof=1)))
    conservative = center + np.where(keep, radius, -radius)
    idx = constrained_order(conservative, base, k)
    chosen = np.isin(np.arange(len(r)), idx)
    # Worst-case change in surrogate score under independent box deviations.
    delta = chosen.astype(int) - keep.astype(int)
    bound = float(delta @ center - abs(delta) @ radius)
    if bound < -1e-9:
        raise ArithmeticError("Infeasible score certificate")
    return dict(
        idx=idx,
        ridge=base,
        anchor=anchor,
        old=old,
        keep=keep,
        selected=chosen,
        k=k,
        center=center,
        radius=radius,
        score=conservative,
        proxy_bound=bound,
        probability=q,
    )


def panel(source, references, mask=None):
    if mask is None:
        mask = np.ones(len(I), bool)
    source = np.ascontiguousarray(source, dtype=float)
    refs = [np.ascontiguousarray(v, dtype=float) for v in references]
    pool, F, *_ = m.panel(source, refs, mask)
    return pool, F


def decide(F, fit, k=None):
    a, b = m.heads(F, fit)
    return scores(
        F[:, m.NAMES.index("ridge")], F[:, m.NAMES.index("constant")], a, b, k
    )


def shortlist(source, references, mask=None, k=None, fit=None):
    pool, F = panel(source, references, mask)
    out = decide(F, load() if fit is None else fit, k)
    return dict(
        **out,
        pool=pool,
        chosen=pool[out["idx"]],
        baseline=pool[out["ridge"]],
        fixed=pool[out["anchor"]],
    )
