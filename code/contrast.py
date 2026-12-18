"""Historical cover contrast fitting. Evaluation cohorts are never opened here."""

import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from paircover.predict import affinity, stack, project, task, calibrate, FEATURES
from paircover import objective
from develop import organs


def open_old(w, g, n):
    root = w / f"forward_{n}_{g}"
    with np.load(root.with_suffix(".npz")) as f:
        q = stack(f["x0"], [f[f"x{i}"] for i in range(1, 11)])
        ix = f["ix"]
        y = f["y"]
        genes = f["genes"]
    prefix = f"{g}_{n}_"
    with np.load("code/historical_candidates.npz") as f:
        if not np.array_equal(genes, f[prefix + "genes"]):
            raise ValueError("Historical gene mismatch")
        alts = {
            k[len(prefix) :]: f[k]
            for k in f.files
            if k.startswith(prefix) and k != prefix + "genes"
        }
    return q, ix, y, alts


def build(t):
    w, g, n = t
    q, ix, y, alts = open_old(w, g, n)
    a, b, k = task(q, ix, y, list(alts.values()))
    return (a, b, k)


def check(t):
    w, g, n, moments = t
    q, ix, y, alts = open_old(w, g, n)
    target = np.abs(np.corrcoef(y))
    rows = []
    for eta in [0.0, 1.0, 4.0, 16.0]:
        b = calibrate(moments, eta)
        a = affinity(q, b)
        r = project(a, alts["Seed"])
        rows.append(
            dict(
                organ=g,
                size=n,
                eta=eta,
                score=objective(target, r.cover[ix]),
                mean_model=objective(target, alts["Mean"][ix]),
                start=r.start,
            )
        )
    print(g, n, flush=True)
    return rows


def main(w):
    items = [(w, g, n) for n in (300, 1000) for g in organs]
    with ProcessPoolExecutor(2) as pool:
        d = {(g, n): r for (_, g, n), r in zip(items, pool.map(build, items))}
        ranks = [(g, n, k) for (g, n), (_, _, k) in d.items()]
        pd.DataFrame(ranks, columns=["organ", "size", "rank"]).to_csv(
            "results/ranks.csv", index=False
        )
        np.savez(
            "results/contrast_moments.npz",
            **{f"{g}_{n}": np.stack([a, p]) for (g, n), (a, p, _) in d.items()},
        )
        jobs = [(w, g, n, [d[h, n][:2] for h in organs if h != g]) for w, g, n in items]
        rows = sum(pool.map(check, jobs), [])
    out = pd.DataFrame(rows)
    out.to_csv("results/selection.csv", index=False)
    print(out.groupby(["size", "eta"])[["score", "mean_model"]].mean())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
