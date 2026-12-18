"""Analysis helpers. All paths resolve from the root of the bundled PairCover study."""

from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from paircover import shared, objective as objective, Config, optimize as optimize
from paircover.predict import (
    FEATURES,
    stack,
    source_seed,
    project,
    affinity,
    normalized,
)
from paircover.consensus import Consensus, solve
from train import path
from evaluate import groups as groups, absolute as absolute, signflip

BASE = Path("replication")
OUT = BASE / "results"
FIG = BASE / "figures"
STUDIES = json.loads((BASE / "protocol.json").read_text())["targets"]
ORGS = list(STUDIES)
R1 = [1, 3, 5, 7, 9]
R2 = [2, 4, 6, 8, 10]
PCOLS = ["Learn", "Hard", "Mean", "Seed"]
WCOLS = ["signed", "unsigned", "bicor"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    for line in (BASE / "protocol.sha256").read_text().splitlines():
        h, f = line.split("  ", 1)
        if digest(Path(f)) != h:
            raise ValueError("Unexpected study version " + f)


def weights(g, n=300):
    d = pd.read_csv("results/weights.csv", float_precision="round_trip")
    sel = d[(d.organ == g) & (d.model == "Learn") & (d["size"] == n)]
    assert len(sel) == 1 and g not in sel.calibration.iloc[0].split("|")
    return sel.loc[:, list(FEATURES)].to_numpy()[0]


def source(w, g, n):
    with np.load(path(w, g, n).with_suffix(".npz")) as f:
        return f["genes"], [f[f"x{i}"] for i in range(11)]


def old():
    return pd.read_csv(
        "results/memberships.csv.gz",
        keep_default_na=False,
        dtype={"gene": str, "modules": str},
    )


def masks(d, g, n, genes):
    block = d[(d.organ == g) & (d["size"] == n)]
    result = {}
    for name, t in block.groupby("method", sort=False):
        np.testing.assert_array_equal(t.gene, genes)
        lists = [[int(x) - 1 for x in entry.split("|") if x] for entry in t.modules]
        m = np.zeros((n, 1 + max((k for row in lists for k in row), default=-1)), bool)
        for i, ids in enumerate(lists):
            m[i, ids] = True
        result[name] = m
    return result


def categories(x):
    x = np.asarray(x)
    return np.equal.outer(x, np.unique(x[x > 0]))


def encode(h):
    return ["|".join(map(str, np.flatnonzero(row) + 1)) for row in h]


def save_rows(rows, g, side, key, genes, m):
    rows.extend(
        zip(
            [g] * len(genes),
            [side] * len(genes),
            [key] * len(genes),
            genes,
            encode(m),
            strict=True,
        )
    )


def csvzip(rows, p):
    pd.DataFrame(rows, columns=["organ", "side", "method", "gene", "modules"]).to_csv(
        p, index=False, compression={"method": "gzip", "mtime": 0}
    )


def corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not x.size or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return normalized(x) @ normalized(y)


def match(a, b):
    a = a[:, a.any(0)].astype(float)
    b = b[:, b.any(0)].astype(float)
    if not a.shape[1] or not b.shape[1]:
        return np.nan
    hit = a.T @ b
    jac = hit / (a.sum(0)[:, None] + b.sum(0) - hit)
    return (jac.max(1).mean() + jac.max(0).mean()) / 2


def agreement(a, b):
    assert len(a) == len(b)
    ix = np.triu_indices(len(a), 1)
    x = shared(a)[ix]
    y = shared(b)[ix]
    u, v = a.sum(1) > 1, b.sum(1) > 1
    return dict(
        mcc=corr(x, y),
        jaccard=match(a, b),
        dual_mcc=corr(u, v),
        dual_a=u.sum(),
        dual_b=v.sum(),
        both_dual=(u & v).sum(),
        cover_a=a.any(1).mean(),
        cover_b=b.any(1).mean(),
        modules_a=a.shape[1],
        modules_b=b.shape[1],
        positive_a=int(x.sum()),
        positive_b=int(y.sum()),
        positive_both=int((x & y).sum()),
    )


def fits(g, x, refs):
    q = stack(x, refs)
    a = affinity(q, weights(g))
    h = source_seed(q)
    learn = project(a, h)
    hard = project(a, source_seed(q, Config(max_memberships=1)), overlap=False)
    mean = solve(np.minimum(abs(q), 1.0) ** 1.5, h, Consensus(tail=1.0))
    return dict(Learn=learn.cover, Hard=hard.cover, Mean=mean.cover, Seed=h), dict(
        Learn=learn.status, Hard=hard.status, Mean=mean.status, Seed="initializer"
    )


def summaries(d, names, endpoint):
    rows = []
    for key in names:
        diff = (d.Learn - d[key]).reindex(ORGS).to_numpy()
        complete = np.isfinite(diff).all()
        wins = int((diff > 1e-12).sum())
        rows.append(
            dict(
                endpoint=endpoint,
                against=key,
                learn=d.Learn.to_numpy().mean(),
                control=d[key].to_numpy().mean(),
                delta=diff.mean(),
                wins=wins,
                four_source_delta=diff[:4].mean(),
                min_loo=np.min((diff.sum() - diff) / 5),
                sign_flip=signflip(diff),
                complete=complete,
                rule=bool(complete and wins >= 4 and diff.mean() > 0),
            )
        )
    return rows
