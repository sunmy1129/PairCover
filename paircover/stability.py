"""Exploratory label-free split-half reliability. Never uses the evaluation cohort."""

import numpy as np
from .transfer import unit


def split_reliability(source):
    x = np.asarray(source, float)
    if x.shape != (300, 20) or not np.isfinite(x).all():
        raise ValueError("This analysis requires 300 genes and 20 observations")
    rng = np.random.default_rng(62617)
    i, j = np.triu_indices(300, 1)
    y = []
    for _ in range(12):
        scores = []
        for idx in np.split(rng.permutation(20), 2):
            v = x[:, idx]
            v = v - v.mean(1, keepdims=True)
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-14)
            scores.append(abs((v @ v.T)[i, j]))
        sets = [np.argsort(-v, kind="stable") for v in scores]
        for s, t in (sets, sets[::-1]):
            y.append(np.isin(s[:100], t[: len(i) // 20]).mean())
    expected = (len(i) // 20) / len(i)
    return float(np.clip((np.mean(y) - expected) / (1 - expected), 0, 1))


def mix(guarded, ridge, fixed, reliability):
    if not 0 <= reliability <= 1:
        raise ValueError("Expected a weight in [0,1]")
    consensus = unit(unit(ridge) + unit(fixed))
    return reliability * unit(guarded) + (1 - reliability) * consensus


def adaptive(source, references, scores):
    """Score the exploratory alternative. The primary model remains unchanged."""
    from .predict import stack
    from .consensus import normalize

    rel = split_reliability(source)
    q = stack(source, references)
    v = normalize(np.minimum(abs(q), 1.0) ** 1.5)[:, *np.triu_indices(300, 1)]
    fixed = v[0] + v[1:].mean(0)
    return mix(scores["protected"], scores["ridge"], fixed, rel), rel
