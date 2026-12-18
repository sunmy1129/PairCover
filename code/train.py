"""Estimate covers on new source cohorts only."""

from pathlib import Path
from dataclasses import replace
import sys, time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from paircover import Config, objective, shared
from paircover.predict import FEATURES, stack, affinity, project, source_seed
from paircover.consensus import Consensus, solve, transfer, normalize
from data import spec, out


def train(item):
    w, g, n = item
    coefs = pd.read_csv(out / "weights.csv", float_precision="round_trip")
    b = coefs[(coefs.organ == g) & (coefs["size"] == n)].set_index("model")
    root = w / g / f"forward_{n}_{g}"
    with np.load(root.with_suffix(".npz")) as d:
        x = d["x0"]
        refs = [d[f"x{i}"] for i in range(1, 11)]
    t = time.perf_counter()
    q = stack(x, refs)
    seed = source_seed(q)
    a = affinity(q, b.loc["Learn", list(FEATURES)].values)
    fit = project(a, seed)
    seconds = time.perf_counter() - t
    if not fit.trace:
        raise ValueError("Uninformative " + g)
    models = {"Learn": fit.cover, "Initial": fit.seed, "Seed": seed}
    rows = []

    def record(k, r):
        rows.append(
            dict(
                organ=g,
                size=n,
                method=k,
                start=r.start,
                status=r.status,
                sweeps=len(r.trace) - 1,
                initial=r.trace[0],
                final=r.trace[-1],
                seconds=seconds if k == "Learn" else np.nan,
            )
        )
        models[k] = r.cover

    record("Learn", fit)
    record("OneStart", project(a, seed, multiple=False))
    record("Hard", project(a, source_seed(q, Config(max_memberships=1)), overlap=False))
    for key in ("Contrast", "Two"):
        record(key, project(affinity(q, b.loc[key, list(FEATURES)].values), seed))
    raw = np.minimum(np.abs(q), 1.0)
    c = Consensus()
    base = transfer(x, raw, c)
    if not base.trace:
        raise ValueError((g, base.status))
    np.testing.assert_array_equal(base.seed, seed)
    models["Transfer"] = base.cover
    models["Mean"] = solve(raw**c.power, seed, replace(c, tail=1.0)).cover
    std = normalize(raw**c.power)
    fixed = 0.5 * (std[0] + std[1:].mean(0))
    record("MeanMulti", project(fixed, seed))
    # Reference-only control with equivalent source initialization.
    record("Reference", project(std[1:].mean(0), seed))
    np.savez(root.with_suffix(".fits.npz"), **models)
    print(g, n, fit.start, fit.status, round(seconds, 3), flush=True)
    pd.DataFrame(rows).to_csv(root.with_suffix(".trace.csv"), index=False)


def path(w, g, n):
    return w / g / f"forward_{n}_{g}"


def load(w, g, n):
    root = path(w, g, n)
    with np.load(root.with_suffix(".fits.npz")) as d:
        models = dict(d)
    for ext in [".csv", ".multi.csv"]:
        df = pd.read_csv(root.with_suffix(ext))
        if len(df) != n or df.isna().any().any():
            raise ValueError((g, n, ext))
        for k, c in df.items():
            models[k] = np.equal.outer(c.to_numpy(), np.unique(c[c > 0]))
    return models


def main(w, subset):
    tasks = [
        (w, g, n)
        for g, *_ in spec["pairs"]
        if not subset or g in subset
        for n in (300, 1000)
    ]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(train, tasks))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
