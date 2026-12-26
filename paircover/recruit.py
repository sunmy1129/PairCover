"""Keep the fixed-weight incumbents. Learn only which non-ridge candidates to admit."""

import numpy as np
from . import budget, multirank as m
from .matched import constrained_order


def decide(ridge, fixed, probability, k=None):
    a = np.asarray([ridge, fixed, probability], float)
    if a.ndim != 2 or a.shape[1] < 200 or not np.isfinite(a).all():
        raise ValueError("Expect three finite vectors with at least 200 candidates")
    r, c, p = a
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability")
    top = np.argsort(-r, kind="stable")[:100]
    old = np.isin(np.arange(len(r)), top)
    if k is None:
        k = int((~old[np.argsort(-c, kind="stable")[:100]]).sum())
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("Invalid quota")
    anchor = constrained_order(c, top, k)
    v = m.order(p, c)
    learned = constrained_order(v, top, k)
    keep = anchor[old[anchor]]
    admit = learned[~old[learned]]
    return dict(
        idx=np.r_[keep, admit],
        ridge=top,
        old=old,
        anchor=anchor,
        both=learned,
        k=int(k),
        probability=p,
        score=np.where(old, c, v),
    )


def shortlist(source, references, mask=None, k=None):
    pool, F = budget.panel(
        np.ascontiguousarray(source, float),
        [np.ascontiguousarray(x, float) for x in references],
        mask,
    )
    p = np.mean(m.heads(F, m.load()["support"]), axis=0)
    z = decide(F[:, m.NAMES.index("ridge")], F[:, m.NAMES.index("constant")], p, k)
    return dict(
        **z,
        pool=pool,
        chosen=pool[z["idx"]],
        baseline=pool[z["ridge"]],
        fixed=pool[z["anchor"]],
    )
