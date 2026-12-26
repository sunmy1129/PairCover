"""Predict the joint fate of an incumbent and a challenger from historical data."""

from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from . import risk

EDGE = (
    "source",
    "degree",
    "bank",
    "coherence",
    "jack",
    "spread",
    "gap",
    "floor",
    "leverage",
    "rep",
    "support",
    "neighbours",
    "endpoints",
    "relative",
)
COL = (0, 4, 5, 8, 13, 15, 22, 23, 25, 26, 29, 31, 34, 35)
ABSOLUTE = EDGE + ("local", "tree", "vote", "pearson", "signed_vote", "relative_bank")
CONTEXT = (
    "source_mean",
    "bank_mean",
    "n_changes",
    "covary",
    "vote_loss",
    "vote_gain",
    "strength",
    "cohesion",
    "overlap",
    "bank_ridge",
    "local_ridge",
    "tree_ridge",
)
EXTRA = tuple(side + "_" + k for side in ("old", "new") for k in ABSOLUTE) + CONTEXT


def signatures(evidence, bank, keep, ridge, new, old):
    """Capture separate evidence for the two edges, including joint reference outcomes."""
    s, x, diag, src, m = evidence
    i, j = risk.I, risk.J
    v = np.stack([np.corrcoef(b)[i, j] for b in bank])
    if not np.isfinite(v).all():
        raise ValueError("Invalid reference correlations")
    n = int(keep.sum()) // 20
    cutoff = np.partition(abs(v[:, keep]), -n, axis=1)[:, [-n]]
    hit = abs(v) >= cutoff

    def one(ix):
        return np.column_stack(
            [
                x[ix][:, COL],
                s["local"][ix],
                s["unprotected"][ix],
                hit[:, ix].mean(0),
                abs(v[:, ix]).mean(0),
                (np.sign(v[:, ix] * src[ix]) * hit[:, ix]).mean(0),
                (abs(v[:, ix]) - cutoff).mean(0),
            ]
        )

    before, after = hit[:, old], hit[:, new]
    z = np.repeat(
        np.array([[abs(src).mean(), abs(m).mean(), len(new)]]), len(new), axis=0
    )
    shared = np.zeros(len(old))
    for a in (i, j):
        for b in (i, j):
            shared += a[old] == b[new]
    common = np.column_stack(
        [
            z,
            (before & after).mean(0),
            (before & ~after).mean(0),
            (~before & after).mean(0),
            np.full(len(new), x[ridge, 0].mean()),
            np.full(len(new), x[ridge, 29].mean()),
            shared,
            np.full(len(new), hit[:, ridge].mean()),
            np.full(len(new), s["local"][ridge].mean()),
            np.full(len(new), s["unprotected"][ridge].mean()),
        ]
    )
    return np.column_stack([one(old), one(new), common])


def describe(source, bank, keep, model, evaluator=None):
    ev = risk.scores(source, bank, model["fixed_weight"], evaluator=evaluator)
    r, a, new, old, f, c = risk.describe(ev, keep)
    u = signatures(ev, bank, keep, r, new, old)
    raw = risk.predict(model["exchange"], f)
    return r, a, new, old, raw, np.column_stack([f, u]), ev[0]


KEYS = risk.EXCHANGE + EXTRA


def features(f, p, kind):
    data = dict(zip(KEYS, f.T))
    cols = {
        "score": ["tree", "local"],
        "bank": ["vote", "relative_bank", "signed_vote"],
        "tree": ["tree"],
        "joint": ["tree", "local", "vote", "signed_vote", "leverage", "endpoints"],
        "relative": [
            "tree",
            "local",
            "relative_bank",
            "signed_vote",
            "rep",
            "floor",
            "leverage",
            "endpoints",
            "relative",
        ],
        "both": ["tree", "local", "vote", "relative_bank", "signed_vote"],
        "full": list(ABSOLUTE),
        "context": ["tree", "local", "vote", "relative_bank", "signed_vote"],
    }[kind]
    x = [np.column_stack([data[s + "_" + k] for k in cols]) for s in ("old", "new")]
    avg = (x[0] + x[1]) / 2
    diff = (x[1] - x[0]) / 2
    context = (
        [
            "bank_ridge",
            "tree_ridge",
            "source_mean",
            "bank_mean",
            "cohesion",
            "log_alignment",
            "stability",
        ]
        if kind in ("context", "full")
        else []
    )
    return np.column_stack(
        [
            avg,
            diff,
            *[data[q] for q in context],
            np.log(np.maximum(p[:, [0, 2]], 1.0e-10)),
        ]
    )


def design(v, fit):
    # outcomes (00,01,10,11); common strength and antisymmetric advantage
    z = np.clip((v - fit["center"]) / fit["scale"], -4.0, 4.0)
    nc = 7 if fit["kind"] in ("context", "full") else 0
    d = (z.shape[1] - 2 - nc) // 2
    mean = np.column_stack([np.ones(len(z)) * 4, z[:, :d], z[:, 2 * d : 2 * d + nc]])
    diff = np.column_stack([np.ones(len(z)) * 4, z[:, d : 2 * d], z[:, -2:]])
    association = np.ones((len(z), 1)) * 4
    if fit["kind"] in ("joint", "context", "full"):
        association = np.column_stack([association, z[:, :d]])
    return np.concatenate(
        [
            mean[:, None, :] * np.array([-1, 0, 0, 1])[None, :, None],
            diff[:, None, :] * np.array([0, 1, -1, 0])[None, :, None],
            association[:, None, :] * np.array([1, -1, -1, 1])[None, :, None],
        ],
        axis=2,
    )


def predict(f, p, fit):
    z = design(features(f, p, fit["kind"]), fit)
    q = softmax(z @ fit["coef"], axis=1)
    return np.column_stack([q[:, 2], q[:, 0] + q[:, 3], q[:, 1]])


def pooled(p, fit):
    from .calibration import transform

    return transform(p, [fit["pooled"]])


def forecast(f, p, fit):
    """Forecast all original proposals before any decisions are made."""
    f, p = np.asarray(f, float), np.asarray(p, float)
    if (
        p.shape != (len(f), 3)
        or f.shape != (len(p), len(KEYS))
        or not np.isfinite(f).all()
    ):
        raise ValueError("Expected one finite feature row per proposal")
    if list(KEYS) != fit["features"]:
        raise ValueError("Wrong feature schema")
    base = pooled(p, fit)
    q = np.mean([predict(f, p, m) for m in fit["heads"]], axis=0)
    return base, 0.25 * base + 0.75 * q


def guarded(base, q):
    """Back off until the expected gain under the pooled model is at least 90% of its optimum."""
    anchor = risk.select(base)
    net = base[:, 2] - base[:, 0]
    floor = 0.90 * net[anchor].sum()
    for weight in (1.0, 0.5, 0.25, 0.125, 0.0):
        decisions = weight * q + (1 - weight) * base
        pick = risk.select(decisions)
        if net[pick].sum() >= floor - 1.0e-12:
            return pick, weight, decisions
    raise RuntimeError("Missing feasible pooled fallback")


def load():
    return json.loads(Path(__file__).with_name("conditional.json").read_text())


def shortlist(source, references, keep=None, fit=None):
    """No target expression or target-correlation data enter this prediction."""
    if keep is None:
        keep = np.ones(len(risk.I), bool)
    if fit is None:
        fit = load()
    r, a, new, old, p, f, _ = describe(source, references, keep, risk.load())
    base, q = forecast(f, p, fit)
    pick, weight, decision = guarded(base, q)

    def replace(index):
        return np.r_[r[~np.isin(r, old[index])], new[index]]

    return dict(
        chosen=replace(pick),
        baseline=r,
        adaptive=a,
        anchor=replace(risk.select(base)),
        selected=pick,
        proposed=new,
        incumbent=old,
        probabilities=q,
        pooled=base,
        weight=weight,
        decision=decision,
    )
