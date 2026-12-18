"""Exploratory 2 x 2 input selection experiment with a common 1000-gene scoring universe."""

from pathlib import Path
import subprocess, sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from paircover.predict import stack, source_seed, project, affinity, FEATURES
from paircover import objective
from data import spec, out
from train import path, load
from evaluate import absolute


def draw(w, g, j):
    return w / "filter" / f"draw_{g}_{j:02d}"


def indices(w, g, i):
    with np.load(path(w, g, 1000).with_suffix(".npz")) as f:
        allgenes = f["genes"]
    with np.load(path(w, g, 300).with_suffix(".npz")) as f:
        top = f["genes"]
    idx = np.flatnonzero(np.isin(allgenes, top))
    np.testing.assert_array_equal(allgenes[idx], top)
    r = np.random.default_rng(372501 + i)
    return [idx] + [np.sort(r.choice(1000, 300, replace=False)) for _ in range(20)]


def fit_random(item):
    w, i, g = item
    c = pd.read_csv(out / "weights.csv", float_precision="round_trip")
    b = c[(c.organ == g) & (c["size"] == 300) & (c.model == "Learn")][
        list(FEATURES)
    ].values[0]
    with np.load(path(w, g, 1000).with_suffix(".npz")) as f:
        layers = [f[f"x{i}"] for i in range(11)]
    for j, ids in enumerate(indices(w, g, i)[1:], 1):
        dest = draw(w, g, j)
        x = layers[0][ids]
        np.savetxt(dest.with_suffix(".tsv"), x, fmt="%.15g", delimiter="\t")
        q = stack(x, [a[ids] for a in layers[1:]])
        p = project(affinity(q, b), source_seed(q))
        np.savez(dest.with_suffix(".npz"), ids=ids, cover=p.cover, status=p.status)
    print(g, "trained", flush=True)


def measure(w):
    rows = []
    for i, (g, *_) in enumerate(spec["pairs"]):
        with np.load(path(w, g, 1000).with_suffix(".target.npz")) as f:
            mapped = f["ix"]
            q = absolute(f["y"])
        with np.load(path(w, g, 1000).with_suffix(".npz")) as f:
            genes = f["genes"]
        fixed = load(w, g, 300)
        for j, ids in enumerate(indices(w, g, i)):
            if j == 0:
                h = fixed["Learn"]
                a = fixed["signed"]
                status = "fixed"
            else:
                p = draw(w, g, j)
                with np.load(p.with_suffix(".npz")) as f:
                    np.testing.assert_array_equal(ids, f["ids"])
                    h = f["cover"]
                    status = str(f["status"])
                labels = pd.read_csv(p.with_suffix(".csv")).signed.values
                a = np.equal.outer(labels, np.unique(labels[labels > 0]))
            for method, m in [("Learn", h), ("signed", a)]:
                full = np.zeros((1000, m.shape[1]), bool)
                full[ids] = m
                rows.append(
                    dict(
                        organ=g,
                        draw=j,
                        method=method,
                        universe=int(mapped.sum()),
                        retained=int(mapped[ids].sum()),
                        score=objective(q, full[mapped]),
                        status=status if method == "Learn" else "WGCNA",
                        genes="|".join(genes[ids]),
                    )
                )
    r = pd.DataFrame(rows)
    r.to_csv(
        out / "filter_draws.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    p = r.pivot(index=["organ", "draw"], columns="method", values="score")
    selected = p.xs(0, level="draw")
    random = p.drop(0, level="draw").groupby("organ").agg(lambda v: v.values.mean())
    frame = selected.join(random, lsuffix="_top", rsuffix="_random")
    frame["selection_learn"] = selected.Learn - random.Learn
    frame["selection_signed"] = selected.signed - random.signed
    frame["method_top"] = selected.Learn - selected.signed
    frame["method_random"] = random.Learn - random.signed
    frame["interaction"] = frame.method_top - frame.method_random
    np.testing.assert_allclose(
        frame.interaction, frame.selection_learn - frame.selection_signed
    )
    frame.to_csv(out / "filter_effects.csv")
    print("undefined fits", r.score.isna().sum(), flush=True)
    print(frame.round(5).to_string())
    print(frame.apply(lambda v: v.values.mean()).round(6))


if __name__ == "__main__":
    w = Path(sys.argv[1])
    (w / "filter").mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(fit_random, [(w, i, g) for i, (g, *_) in enumerate(spec["pairs"])])
        )
    subprocess.run(["Rscript", "--vanilla", "code/filter.R", w / "filter"], check=True)
    measure(w)
