"""Predict the downside of changing a ridge shortlist. No target responses are inputs."""

from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from .predict import stack
from .transfer import unit
from .tail import measure, load_model, combine, protected, probability, COLUMNS
from .consensus import normalize
from .stability import split_reliability, mix
from .reliable import alignment, concordance

I, J = np.triu_indices(300, 1)
BASE = ("ridge", "adaptive", "unprotected", "constant", "local")
RANKS = (
    "new_ridge",
    "old_ridge",
    "new_adaptive",
    "old_adaptive",
    "ridge_margin",
    "adaptive_margin",
)
TERMS = (0, 3, 5, 8, 9, 13, 15, 16, 22, 24, 25, 26, 28, 29, 30, 34, 35, 36)
DELTA = tuple("d_" + COLUMNS[k] for k in TERMS) + (
    "d_tree_blend",
    "d_constant",
    "d_local",
)
PANEL = (
    "stability",
    "retention",
    "log_alignment",
    "changes",
    "source_strength",
    "bank_strength",
    "adaptive_bank",
    "ridge_bank",
    "adaptive_leverage",
    "ridge_leverage",
    "adaptive_neighbours",
    "ridge_neighbours",
)
CROSS = ("stability_x_bank", "retention_x_source", "stability_x_jackknife")
EXCHANGE = RANKS + DELTA + PANEL + CROSS


def scores(source, references, fixed_weight, *, evaluator=None):
    if np.shape(source) != (300, 20) or len(references) != 10:
        raise ValueError("Expected a 300 by 20 source and ten references")
    model = load_model()
    q = stack(source, references)
    m = q[1:].mean(0)
    z = alignment(q[0], m)
    f = concordance(q[0], m)
    x = measure(source, q)
    if evaluator is None:

        def evaluator(x, name):
            return probability(x, model["experts"][name])

    ridge = x[:, :13] @ model["ridge"]
    local = evaluator(x, "local")
    tree = combine(evaluator(x, model["model"]), ridge, model["ridge_fraction"])
    p, w = protected(tree, local, z, f, model["amount"])
    v = normalize(np.minimum(abs(q), 1.0) ** 1.5)[:, I, J]
    fixed = v[0] + v[1:].mean(0)
    a = split_reliability(source)
    s = dict(
        ridge=ridge,
        adaptive=mix(p, ridge, fixed, a),
        unprotected=tree,
        constant=mix(p, ridge, fixed, fixed_weight),
        local=local,
    )
    return s, x, (a, w, float(np.arcsinh(z))), q[0, I, J], m[I, J]


def proposals(ridge, adaptive):
    """Indices in the eligible vector. Reverse ridge order among displaced items."""
    r = np.argsort(-ridge, kind="stable")[:100]
    a = np.argsort(-adaptive, kind="stable")[:100]
    new = a[~np.isin(a, r)]
    old = r[~np.isin(r, a)][::-1]
    return r, a, new, old


def describe(evidence, keep=None):
    s, x, diag, source, bank = evidence
    if keep is None:
        keep = np.ones(len(I), bool)
    if (
        np.shape(keep) != I.shape
        or np.asarray(keep).dtype != bool
        or np.sum(keep) < 2000
    ):
        raise ValueError(
            "Expected a Boolean availability mask with >=2000 eligible pairs"
        )
    eligible = np.flatnonzero(keep)
    rid, ad, new, old = (
        eligible[ii] for ii in proposals(s["ridge"][eligible], s["adaptive"][eligible])
    )

    # All margins and feature values are computed before the measurement filter.
    def rankcols(k):
        b = unit(s[k]) * np.sqrt(len(I))
        order = np.argsort(-b, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        return np.log(ranks[new]), np.log(ranks[old]), b[new] - b[old]

    rn, ro, dr = rankcols("ridge")
    an, ao, da = rankcols("adaptive")
    d = x[new][:, TERMS] - x[old][:, TERMS]
    ds = []
    for k in BASE[2:]:
        v = unit(s[k]) * np.sqrt(len(I))
        ds.append(v[new] - v[old])
    a, w, z = diag
    context = np.array(
        [
            a,
            w,
            z,
            len(new),
            abs(source).mean(),
            abs(bank).mean(),
            abs(bank[ad]).mean(),
            abs(bank[rid]).mean(),
            x[ad, 25].mean(),
            x[rid, 25].mean(),
            x[ad, 34].mean(),
            x[rid, 34].mean(),
        ]
    )
    features = np.column_stack(
        [
            rn,
            ro,
            an,
            ao,
            dr,
            da,
            d,
            *ds,
            np.broadcast_to(context, (len(new), len(context))),
            a * d[:, TERMS.index(5)],
            w * d[:, 0],
            a * d[:, TERMS.index(13)],
        ]
    )
    if features.shape != (len(new), len(EXCHANGE)) or not np.isfinite(features).all():
        raise ValueError("Invalid exchange features")
    return rid, ad, new, old, features, context


def predict(head, features):
    x = np.asarray(features, float)
    if x.ndim != 2 or x.shape[1] != len(head["center"]) or not np.isfinite(x).all():
        raise ValueError("Incompatible design")
    z = (x - head["center"]) / head["scale"]
    logits = z @ head["coef"] + head["intercept"]
    return softmax(logits, axis=1)


def select(p, cap=10, budget=100):
    """Exact 0-1 knapsack for disjoint changes. Integer budget units are hundredths of a predicted loss."""
    p = np.asarray(p, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or np.min(p, initial=0) < 0
        or not np.allclose(p.sum(1), 1, atol=1e-9, rtol=1e-9)
    ):
        raise ValueError("Expected probabilities for loss, tie and gain")
    if (
        type(cap) != int
        or not 0 <= cap <= 100
        or (budget is not None and (type(budget) != int or not 0 <= budget <= 100))
    ):
        raise ValueError("Invalid cap or budget")
    profit = p[:, 2] - p[:, 0]
    if budget is None:
        return np.argsort(-profit, kind="stable")[: min(cap, int((profit > 0).sum()))]
    charges = np.ceil(100 * p[:, 0]).astype(int)
    n = min(len(p), cap)
    val = np.zeros((n + 1, budget + 1))
    take = np.zeros((len(p), n + 1, budget + 1), bool)
    for j, (gain, c) in enumerate(zip(profit, charges)):
        if gain <= 0 or c > budget:
            continue
        v = val[:-1, : budget + 1 - c] + gain
        use = v > val[1:, c:]
        take[j, 1:, c:] = use
        np.copyto(val[1:, c:], v, where=use)
    chosen = []
    b = budget
    for j in reversed(range(len(p))):
        if take[j, n, b]:
            n -= 1
            b -= charges[j]
            chosen.append(j)
    return np.array(chosen[::-1], int)


def load():
    fit = json.loads(Path(__file__).with_name("risk.json").read_text())
    for k, cols in [("panel", PANEL), ("exchange", EXCHANGE)]:
        if list(cols) != fit[k]["features"]:
            raise ValueError("Incompatible risk model")
    return fit


def shortlist(source, references, keep=None, model=None):
    """Return indices into the complete upper triangle and a ledger of every proposed swap."""
    fit = load() if model is None else model
    ev = scores(source, references, fit["fixed_weight"])
    r, a, new, old, features, context = describe(ev, keep)
    prob = predict(fit["exchange"], features)
    pick = select(prob)
    chosen = np.r_[r[~np.isin(r, old[pick])], new[pick]]
    chosen = chosen[np.argsort(-ev[0]["adaptive"][chosen], kind="stable")]
    risk = float(predict(fit["panel"], context[None, :])[0, 1]) if len(new) else 0.0
    return dict(
        chosen=chosen,
        proposed=new,
        incumbent=old,
        selected=pick,
        probabilities=prob,
        panel_risk=risk,
        baseline=r,
        adaptive=a,
    )
