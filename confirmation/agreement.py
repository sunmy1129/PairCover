"""A single post hoc agreement check. Operates on the complete 300-gene score vectors."""

import numpy as np


def unit(v):
    x = np.asarray(v, float)
    if x.shape != (44850,) or not np.isfinite(x).all():
        raise ValueError("Exactly 44850 finite scores required")
    x = x - x.mean()
    norm = np.linalg.norm(x)
    if norm < 1e-12:
        raise ValueError("Degenerate ranking")
    return x / norm


def alignment_factor(local, ridge):
    idx = np.argsort(-unit(local), kind="stable")[:100]
    other = np.argsort(-unit(ridge), kind="stable")
    k = len(other) // 20
    p = np.isin(idx, other[:k]).mean()
    return float(np.clip((p - k / len(other)) / (1 - k / len(other)), 0, 1))


def mix_scores(adaptive, unprotected, c):
    if not 0 <= c <= 1:
        raise ValueError("Invalid agreement")
    return c * unit(adaptive) + (1 - c) * unit(unprotected)


def score(local, ridge, adaptive, unprotected):
    c = alignment_factor(local, ridge)
    return mix_scores(adaptive, unprotected, c), c


if __name__ == "__main__":
    import argparse
    import pandas as pd
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "pairs", type=Path, help="pairs.csv from paircover-tail --include-stability"
    )
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    d = pd.read_csv(
        a.pairs,
        dtype={"gene1": str, "gene2": str},
        float_precision="round_trip",
        keep_default_na=False,
    )
    d = d.sort_values(["gene1", "gene2"])
    if (
        not (d.gene1 < d.gene2).all()
        or len(set(d.gene1) | set(d.gene2)) != 300
        or d.duplicated(["gene1", "gene2"]).any()
    ):
        raise ValueError("Use the original, complete pairs.csv")
    d["agreement_score"], c = score(
        *(d[k].to_numpy() for k in ["local", "ridge", "adaptive", "unprotected"])
    )
    d["agreement_weight"] = c
    top = (
        d.sort_values("agreement_score", ascending=False, kind="stable")
        .head(100)
        .copy()
    )
    top["agreement_rank"] = np.arange(1, 101)
    top.to_csv(a.out, mode="x", index=False)
