"""Source and reference endpoint evidence for candidate pairs, independent of target expression."""

import numpy as np
from scipy.stats import rankdata
from . import multirank as m

I, J = m.I, m.J
COLUMNS = tuple(
    side + "_" + stat + "_" + summ
    for side in ("source", "bank")
    for stat in ("level", "spread", "robust")
    for summ in ("low", "high")
) + (
    "joint_level",
    "joint_spread",
    "level_stability",
    "spread_stability",
    "responsive",
    "weighted",
    "local_agreement",
    "active_tail",
)


def features(source, bank, pool):
    """Percentiles are relative to the entire source-selected 300-gene panel in each study."""
    if len(bank) != 10 or np.shape(source) != (300, 20):
        raise ValueError("Expected a 300 by 20 source and ten references")
    i, j = I[pool], J[pool]

    def pct(x):
        if x.shape[0] != 300 or not np.isfinite(x).all():
            raise ValueError("Invalid assay")
        lower, median, upper = np.quantile(x, [0.25, 0.5, 0.75], axis=1)
        return (
            rankdata(np.array([median, x.std(axis=1, ddof=1), upper - lower]), axis=1)
            - 0.5
        ) / 300

    p = pct(source)
    ref = np.stack([pct(q) for q in bank])
    out = []
    for view in (p, ref.mean(0)):
        for v in view:
            out.extend([np.minimum(v[i], v[j]), np.maximum(v[i], v[j])])
    h = np.minimum(ref[:, :, i], ref[:, :, j])
    y = np.array([abs(np.corrcoef(q)[i, j]) for q in bank])
    w = h[:, 0, :] * h[:, 1, :]
    sim = np.exp(-3 * np.linalg.norm(p[None, :, :] - ref, axis=1))
    match = sim[:, i] * sim[:, j]
    out.extend(
        [
            h[:, 0].mean(0),
            h[:, 1].mean(0),
            h[:, 0].std(0),
            h[:, 1].std(0),
            w.mean(0),
            (w * y).sum(0) / w.sum(0),
            (match * y).sum(0) / match.sum(0),
            (w * y).max(0),
        ]
    )
    return np.column_stack(out).astype(np.float32)
