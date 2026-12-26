"""Rank the joint candidate pool without requiring target expression."""

import numpy as np
from . import risk, conditional
from scipy.special import expit
from pathlib import Path
import json

I, J = risk.I, risk.J
BASE = ("ridge", "adaptive", "constant", "unprotected")
NAMES = (
    BASE
    + tuple("log_" + k for k in BASE)
    + (
        "local",
        "strength",
        "jack",
        "leverage",
        "gap",
        "bank",
        "spread",
        "support",
        "near",
        "relative",
        "rep",
        "end",
        "s_vote",
        "vote",
        "margin",
        "lower",
        "upper",
        "local_n",
        "local_core",
        "coherent",
        "sign",
        "bank_core",
        "shared_core",
        "support_min",
        "support_mean",
        "recip",
        "switch",
        "neighbor",
        "triangles",
        "stability",
        "alignment",
        "purity",
        "spectrum",
        "ref_density",
        "concentration",
        "effective",
    )
)


def panel(source, bank, keep, evaluator=None):
    old = risk.load()
    ev = risk.scores(source, bank, old["fixed_weight"], evaluator=evaluator)
    r, a, new, inc, f, ctx = risk.describe(ev, keep)
    raw = risk.predict(old["exchange"], f)
    u = conditional.signatures(ev, bank, keep, r, new, inc)
    full = np.column_stack([f, u])
    s, x, diag, src, ref = ev
    eligible = np.flatnonzero(keep)
    ranks = {}
    sc = {}
    for k in BASE:
        order = eligible[np.argsort(-s[k][eligible], kind="stable")]
        v = np.zeros(len(I), int)
        v[order] = np.arange(1, len(order) + 1)
        ranks[k] = v
        sc[k] = risk.unit(s[k]) * np.sqrt(len(I))
    pool = np.flatnonzero(keep & np.logical_or.reduce([ranks[k] <= 200 for k in BASE]))
    w, z = I[pool], J[pool]
    corr = np.stack([np.corrcoef(v) for v in bank])
    vm = corr[:, I, J]
    cut = np.quantile(abs(vm[:, keep]), 0.95, axis=1)
    value = vm[:, pool]
    top = abs(value) >= cut[:, None]
    sign = np.sign(src[pool])

    def square(v):
        q = np.zeros((300, 300))
        q[I, J] = v
        q[J, I] = v
        return q

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
        )

    S = square(src)
    R = square(ref)

    def neighbours(a, size):
        ids = np.argpartition(-abs(a), size, axis=1)[:, :size]
        h = np.zeros_like(a)
        np.put_along_axis(h, ids, np.take_along_axis(np.sign(a), ids, axis=1), axis=1)
        return h

    local = neighbours(S, 25)
    banknet = neighbours(R, 25)
    agreement = dot(S, R)
    mixed = np.vstack([dot(S, c - np.eye(len(S))) for c in corr])
    core = (local[w] * local[z]).mean(1) * sign * 12
    eig = np.linalg.eigvalsh(S + np.eye(len(S)))

    def repeat(a):
        return np.full(len(pool), float(a))

    evidence = np.column_stack(
        [
            *[sc[k][pool] for k in BASE],
            *[np.log(ranks[k][pool]) for k in BASE],
            s["local"][pool],
            x[pool][:, [0, 13, 25, 22, 5, 15, 29, 31, 35, 26, 34]],
            (top * np.sign(value) * sign).mean(0),
            top.mean(0),
            (abs(value) - cut[:, None]).mean(0),
            np.quantile(abs(value), 0.2, axis=0),
            np.quantile(abs(value), 0.8, axis=0),
            dot(S[w], S[z]) * sign,
            core,
            dot(R[w], R[z]) * sign,
            sign,
            (banknet[w] * banknet[z]).mean(1) * sign * 12,
            (local[w] * banknet[z] + banknet[w] * local[z]).mean(1) * sign * 6,
            np.minimum(agreement[w], agreement[z]),
            (agreement[w] + agreement[z]) / 2,
            np.minimum(abs(local[w, z]), abs(local[z, w])),
            abs(value.std(0)),
            np.mean(np.minimum(mixed[:, w], mixed[:, z]), axis=0),
            np.mean((S[w] * S[z]) * sign[:, None], axis=1),
            repeat(ctx[0]),
            repeat(ctx[2]),
            repeat(ctx[4]),
            repeat(eig[-1] / 300),
            repeat(ctx[5]),
            repeat(ctx[6]),
            repeat(1 / np.sum((eig / 300) ** 2)),
        ]
    )
    if evidence.shape != (len(pool), len(NAMES)) or not np.isfinite(evidence).all():
        raise ValueError("Invalid edge design")
    return (
        pool,
        evidence,
        np.searchsorted(pool, inc),
        np.searchsorted(pool, new),
        full,
        raw,
    )


SUPPORT = (
    "ridge",
    "log_constant",
    "log_adaptive",
    "unprotected",
    "local",
    "strength",
    "leverage",
    "s_vote",
    "vote",
    "margin",
    "lower",
    "upper",
    "local_n",
    "sign",
    "coherent",
    "local_core",
    "bank_core",
    "support_mean",
    "support_min",
    "neighbor",
    "end",
    "relative",
    "triangles",
    "jack",
    "near",
)


def load():
    return json.loads(Path(__file__).with_name("multirank.json").read_text())


def evaluate(design, est):
    """Apply exported, finite-input binary histogram trees. Leaves include shrinkage."""
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite candidate features")
    z = np.full(len(design), est["offset"])
    for tree in est["trees"]:
        values, features, cut, left, right, leaf = np.array(tree).T
        idx = np.zeros(len(z), int)
        for _ in range(len(tree)):
            todo = leaf[idx] == 0
            if not todo.any():
                break
            pos = idx[todo]
            mask = design[todo, features[pos].astype(int)] <= cut[pos]
            idx[todo] = np.where(mask, left[pos], right[pos]).astype(int)
        z += values[idx]
    return expit(z)


def heads(F, fit):
    a = F[:, [NAMES.index(k) for k in fit["columns"]]]
    mu = np.broadcast_to(a.mean(axis=0), a.shape)
    return evaluate(a, fit["absolute"]), evaluate(
        np.column_stack((a - mu, mu)), fit["relative"]
    )


def standard(a):
    return (a - a.mean()) / max(0.01, a.std(ddof=1))


def order(q, constant):
    return 0.75 * standard(q) + 0.25 * standard(constant)


def diagnose(q, inc, entr, joint):
    # Independence is a working approximation for the marginal product.
    return 0.75 * q[inc] * (1.0 - q[entr]) + 0.25 * joint[:, 0]


def predict(F, inc, entr, Z, p, fit):
    raw, rel = heads(F, fit["support"])
    q = (raw + rel) / 2.0
    base, joint = conditional.forecast(Z, p, fit["joint"])
    score = order(q, F[:, NAMES.index("constant")])
    return dict(
        score=score,
        probability=q,
        absolute=raw,
        relative=rel,
        loss=diagnose(q, inc, entr, joint),
        joint=joint,
        pooled=base,
    )


def shortlist(source, references, keep=None, fit=None):
    if keep is None:
        keep = np.ones(len(I), bool)
    # Match the row layout of the locked panel extractor before any reductions.
    source = np.ascontiguousarray(source, dtype=float)
    references = [np.ascontiguousarray(v, dtype=float) for v in references]
    pool, F, inc, entr, Z, p = panel(source, references, keep)
    v = predict(F, inc, entr, Z, p, load() if fit is None else fit)
    idx = np.argsort(-v["score"], kind="stable")[:100]
    return dict(
        chosen=pool[idx],
        score=v["score"][idx],
        hit=v["probability"][idx],
        incumbent=pool[inc],
        proposed=pool[entr],
        loss=v["loss"],
        size=len(pool),
    )
