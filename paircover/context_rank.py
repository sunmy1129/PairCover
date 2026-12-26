"""Two separate matched-budget decisions. This module never accepts target labels."""

import numpy as np
import json
from functools import lru_cache
from pathlib import Path
from . import multirank as m, context, endpoint, budget
from .matched import constrained_order

NAMES = (
    list(m.SUPPORT)
    + list(endpoint.COLUMNS)
    + list(context.MARGINAL)
    + list(context.CONTEXT)
)


@lru_cache(maxsize=1)
def load():
    return json.loads(Path(__file__).with_name("context_rank.json").read_text())


def predict(matrix, key):
    matrix = np.asarray(matrix, float)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != len(NAMES)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Expected finite context features in published order")
    fit = load()[key]
    x = matrix[:, [NAMES.index(v) for v in fit["columns"]]]
    mu = np.broadcast_to(x.mean(0), x.shape)
    return (
        m.evaluate(x, fit["absolute"])
        + m.evaluate(np.column_stack((x - mu, mu)), fit["relative"])
    ) / 2


def decide(ridge, fixed, retain, admit, k=None):
    data = np.asarray([ridge, fixed, retain, admit], float)
    if (
        data.ndim != 2
        or data.shape[1] < 200
        or not np.isfinite(data).all()
        or (data[2:] < 0).any()
        or (data[2:] > 1).any()
    ):
        raise ValueError(
            "Expected finite scores and probabilities for at least 200 candidates"
        )
    r, c, a, b = data
    top = np.argsort(-r, kind="stable")[:100]
    old = np.isin(np.arange(len(r)), top)
    if k is None:
        k = int((~old[np.argsort(-c, kind="stable")[:100]]).sum())
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("Invalid replacement count")
    score = np.where(old, m.order(a, c), m.order(b, c))
    idx = constrained_order(score, top, k)
    return dict(
        idx=idx,
        ridge=top,
        old=old,
        k=int(k),
        score=score,
        retained=idx[old[idx]],
        admitted=idx[~old[idx]],
    )


def select(features, fixed, pool, k=None):
    pool = np.asarray(pool)
    if (
        pool.ndim != 1
        or pool.dtype.kind not in "ui"
        or len(np.unique(pool)) != len(pool)
        or (pool < 0).any()
        or (pool >= len(context.I)).any()
        or len(pool) != len(features)
    ):
        raise ValueError("Invalid candidate pair indices")
    p, q = [predict(features, key) for key in ("full", "mean")]
    z = decide(np.asarray(features)[:, NAMES.index("ridge")], fixed, p, q, k)
    return dict(**z, pool=pool, chosen=pool[z["idx"]], baseline=pool[z["ridge"]])


def combine(F, E, A):
    return np.column_stack((F[:, [m.NAMES.index(k) for k in m.SUPPORT]], E, A))


def shortlist(source, references, archive, mask=None, k=None):
    """Aligned 300-row arrays. Use NaN rows for genes absent from auxiliary studies."""
    x = np.ascontiguousarray(source, float)
    b = [np.ascontiguousarray(t, float) for t in references]
    if (
        x.shape != (300, 20)
        or len(b) != 10
        or not np.isfinite(x).all()
        or (x.std(1) < 1e-12).any()
    ):
        raise ValueError("Require a variable 300 x 20 source and ten reference studies")
    if any(
        z.ndim != 2 or z.shape[0] != 300 or z.shape[1] < 3 or not np.isfinite(z).all()
        for z in b
    ):
        raise ValueError("Invalid reference")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != context.I.shape or mask.dtype != bool or mask.sum() < 2000:
            raise ValueError("Need a Boolean mask with at least 2000 eligible pairs")
    pool, F = budget.panel(x, b, mask)
    E = endpoint.features(x, b, pool)
    A = context.archive_features(x, archive, pool)
    return select(combine(F, E, A), F[:, m.NAMES.index("constant")], pool, k)


def main():
    import argparse, csv

    cli = argparse.ArgumentParser(
        description="Rank a feature panel without evaluation outcomes"
    )
    cli.add_argument("input", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--panel", type=int, default=0)
    cli.add_argument("--k", type=int)
    opts = cli.parse_args()
    if opts.input.resolve() == opts.out.resolve():
        cli.error("Choose a distinct output")
    with np.load(opts.input, allow_pickle=False) as raw:
        offsets = raw["offsets"]
        if not 0 <= opts.panel < len(offsets) - 1:
            cli.error("Panel out of bounds")
        ix = slice(*offsets[opts.panel : opts.panel + 2])
        out = select(raw["features"][ix], raw["fixed"][ix], raw["pool"][ix], opts.k)
        genes = raw["genes"][opts.panel] if "genes" in raw else np.arange(300)
    with opts.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["pair_index", "gene_1", "gene_2", "stratum", "within_stratum_score"]
        )
        for i in out["idx"]:
            j = out["pool"][i]
            w.writerow(
                [
                    j,
                    genes[context.I[j]],
                    genes[context.J[j]],
                    "retained" if out["old"][i] else "admitted",
                    out["score"][i],
                ]
            )
