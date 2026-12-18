import sys
from pathlib import Path
import numpy as np
import pandas as pd
from paircover.predict import (
    statistics,
    coefficients,
    stack,
    affinity,
    source_seed,
    project,
    FEATURES,
)
from paircover import objective
from concurrent.futures import ProcessPoolExecutor

organs = ["ovary", "pancreas", "liver", "colon", "gastric", "kidney"]


def tasks(z):
    name, size, w = z
    with np.load(w / f"forward_{size}_{name}.npz") as f:
        q = stack(f["x0"], [f[f"x{i}"] for i in range(1, 11)])
        return statistics(q, f["ix"], f["y"])


def run(z):
    name, size, w, stats = z
    with np.load(w / f"forward_{size}_{name}.npz") as f:
        q = stack(f["x0"], [f[f"x{i}"] for i in range(1, 11)])
        ix = f["ix"]
        target = np.abs(np.corrcoef(f["y"]))
    seed = source_seed(q)
    fitted = [t for g, t in stats.items() if g != name]
    out = []
    for penalty in [0.01, 0.1, 1.0]:
        b = coefficients(fitted, penalty)
        a = affinity(q, b)
        for multiple in [False, True]:
            r = project(a, seed, multiple=multiple)
            out.append(
                dict(
                    size=size,
                    organ=name,
                    penalty=penalty,
                    multiple=multiple,
                    start=r.start,
                    score=objective(target, r.cover[ix]),
                    seed=objective(target, seed[ix]),
                )
            )
    print(name, size, flush=True)
    return out


def main(w):
    with ProcessPoolExecutor(2) as pool:
        t = [(g, s, w) for s in [300, 1000] for g in organs]
        v = dict(zip([(g, s) for g, s, _ in t], pool.map(tasks, t)))
        np.savez(
            "results/task_moments.npz",
            **{
                f"{g}_{s}": np.column_stack([mat, vec])
                for (g, s), (mat, vec) in v.items()
            },
        )
        rows = sum(
            pool.map(run, [(g, s, w, {h: v[h, s] for h in organs}) for g, s, _ in t]),
            [],
        )
    d = pd.DataFrame(rows)
    d.to_csv("results/development.csv", index=False)
    print(d.groupby(["size", "penalty", "multiple"])[["score", "seed"]].mean())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
