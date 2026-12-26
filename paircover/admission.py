"""An equal-turnover test of adding gene-level measurements only to admission."""

from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from . import endpoint as ep, budget, multirank as m
from .matched import constrained_order


@lru_cache(maxsize=1)
def load():
    return json.loads(Path(__file__).with_name("admission.json").read_text())


def estimates(F, E, fit):
    names = list(m.NAMES) + list(ep.COLUMNS)
    matrix = np.column_stack((F, E))
    raw = matrix[:, [names.index(k) for k in fit["columns"]]]
    mu = np.broadcast_to(raw.mean(0), raw.shape)
    return (
        m.evaluate(raw, fit["absolute"])
        + m.evaluate(np.column_stack((raw - mu, mu)), fit["relative"])
    ) / 2


def decide(ridge, fixed, original, extended, k=None):
    r, c, p, q = np.asarray([ridge, fixed, original, extended], float)
    if r.ndim != 1 or len(r) < 200 or not np.isfinite([r, c, p, q]).all():
        raise ValueError(
            "Need four finite vectors of equal length with at least 200 candidates"
        )
    if (np.minimum(p, q) < 0).any() or (np.maximum(p, q) > 1).any():
        raise ValueError("Probability out of range")
    top = np.argsort(-r, kind="stable")[:100]
    old = np.isin(np.arange(len(r)), top)
    if k is None:
        k = int((~old[np.argsort(-c, kind="stable")[:100]]).sum())
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("Invalid quota")
    anchor = constrained_order(c, top, k)
    retention = m.order(p, c)
    scores0 = np.where(old, retention, p)
    scores1 = q
    score = np.where(old, scores0, scores1)
    simple = constrained_order(scores0, top, k)
    idx = constrained_order(score, top, k)
    assert set(idx[old[idx]]) == set(simple[old[simple]])
    assert len(idx) == 100 and len(idx[~old[idx]]) == k
    return dict(
        idx=idx,
        ridge=top,
        anchor=anchor,
        old=old,
        k=int(k),
        simple=simple,
        score=score,
        ordinary=p,
        enhanced=q,
    )


def shortlist(source, references, mask=None, k=None):
    """No target measurements are needed. The optional mask defines assay support."""
    x = np.ascontiguousarray(source, dtype=float)
    b = [np.ascontiguousarray(z, dtype=float) for z in references]
    pool, F = budget.panel(x, b, mask)
    E = ep.features(x, b, pool)
    p, q = (estimates(F, E, load()[key]) for key in ("original", "extended"))
    z = decide(F[:, m.NAMES.index("ridge")], F[:, m.NAMES.index("constant")], p, q, k)
    return dict(
        **z,
        pool=pool,
        chosen=pool[z["idx"]],
        comparator=pool[z["simple"]],
        baseline=pool[z["ridge"]],
        fixed=pool[z["anchor"]],
    )
