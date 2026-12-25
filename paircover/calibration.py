"""Calibrate only the original policy's accepted exchanges. No target expression input."""

import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from . import risk


def load():
    return json.loads(Path(__file__).with_name("calibration.json").read_text())


def transform(p, params):
    p = np.asarray(p, float)
    if (
        p.ndim != 2
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Expected probability rows")
    logits = np.log(np.maximum(p, 1e-12))
    return np.mean(
        [softmax(t["power"] * logits + np.array(t["bias"]), axis=1) for t in params],
        axis=0,
    )


def revise(prob, selected, fit):
    """Returns forecasts and local decisions for the fixed set of original offers."""
    q = transform(np.asarray(prob)[selected], fit["selected"])
    return q, risk.select(q)


def shortlist(source, references, keep=None, model=None):
    fit = load() if model is None else model
    raw = risk.shortlist(source, references, keep)
    ix = raw["selected"]
    q, loc = revise(raw["probabilities"], ix, fit)
    take = ix[loc]
    # Preserve ridge order for retained incumbents and proposal order for entrants.
    baseline = raw["baseline"]
    chosen = np.r_[
        baseline[~np.isin(baseline, raw["incumbent"][take])], raw["proposed"][take]
    ]
    r = raw["panel_risk"]
    panel = (
        float(transform([[1 - r, r]], fit["panel"])[0, 1])
        if len(raw["proposed"])
        else 0.0
    )
    return dict(
        chosen=chosen, panel_risk=panel, probabilities=q, selected=take, raw=raw
    )
