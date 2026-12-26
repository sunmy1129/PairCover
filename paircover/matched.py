"""Descriptive count-matched comparator. The primary model remains unchanged."""

import numpy as np
from . import multirank as m


def constrained_order(scores, baseline, k):
    """Highest additive score at exactly k changes from baseline. Return in score order."""
    scores = np.asarray(scores, dtype=float)
    baseline = np.asarray(baseline)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite one-dimensional scores")
    if (
        baseline.ndim != 1
        or baseline.dtype.kind not in "iu"
        or len(np.unique(baseline)) != len(baseline)
        or np.any((baseline < 0) | (baseline >= len(scores)))
    ):
        raise ValueError("Expected distinct baseline indices")
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= min(
        len(baseline), len(scores) - len(baseline)
    ):
        raise ValueError("Infeasible replacement count")
    order = np.argsort(-scores, kind="stable")
    same = np.isin(order, baseline)
    selected = np.r_[order[same][: len(baseline) - k], order[~same][:k]]
    return order[np.isin(order, selected)]


def matched_shortlist(source, references, keep=None, fit=None):
    if keep is None:
        keep = np.ones(len(m.I), bool)
    # Match the row layout of the locked panel extractor before any reductions.
    source = np.ascontiguousarray(source, dtype=float)
    references = [np.ascontiguousarray(v, dtype=float) for v in references]
    pool, F, inc, entr, _, _ = m.panel(source, references, keep)
    if fit is None:
        fit = m.load()
    q = np.mean(m.heads(F, fit["support"]), axis=0)
    fixed = F[:, m.NAMES.index("constant")]
    score = m.order(q, fixed)
    r, c = [
        np.argsort(-v, kind="stable")[:100]
        for v in (F[:, m.NAMES.index("ridge")], fixed)
    ]
    k = int((~np.isin(c, r)).sum())
    idx = constrained_order(score, r, k)
    return dict(
        chosen=pool[idx],
        score=score[idx],
        hit=q[idx],
        incumbent=pool[inc],
        proposed=pool[entr],
        loss=q[inc] * (1 - q[entr]),
        size=len(pool),
        changes=k,
        baseline=pool[r],
        fixed=pool[c],
    )
