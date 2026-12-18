"""Stress test the fixed 300-gene estimator under compatible and conflicting reference studies."""

from pathlib import Path
import json, sys, subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from paircover import shared, objective
from paircover.predict import stack, source_seed, affinity, project
from paircover.consensus import solve, Consensus
from evaluate import absolute


def sample(idx):
    rng = np.random.default_rng(775108 + idx)
    overlap = (idx // 15) % 2
    mismatch = idx // 30
    labels = rng.permutation(np.repeat(np.arange(9), 30))
    t = labels[:, None] == np.arange(9)
    if overlap:
        a = rng.choice(270, 68, replace=False)
        t[a, (labels[a] + rng.integers(1, 9, len(a))) % 9] = True
    truth = np.vstack((t, np.zeros((30, 9), bool)))[rng.permutation(300)]

    def draw(h, n):
        w = rng.uniform(0.3, 0.88, (300, 1))
        load = w * h / np.sqrt(np.maximum(h.sum(1, keepdims=True), 1))
        return load @ rng.standard_normal((9, n)) + np.sqrt(
            1 - (load**2).sum(1, keepdims=True)
        ) * rng.standard_normal((300, n))

    other = truth[rng.permutation(300)] if mismatch else truth
    x = draw(truth, 45)
    y = draw(truth, 90)
    refs = [draw(other, 60) for _ in range(10)]
    return x, refs, y, truth, dict(idx=idx, overlap=overlap, mismatch=mismatch)


def run(item):
    w, i = item
    x, refs, y, t, meta = sample(i)
    b = json.loads(Path("paircover/weights.json").read_text())["weights"]["300"]
    q = stack(x, refs)
    seed = source_seed(q)
    models = {
        "Learn": project(affinity(q, b), seed).cover,
        "Mean": solve(abs(q) ** 1.5, seed, Consensus(tail=1.0)).cover,
        "Seed": seed,
    }
    for k, col in pd.read_csv(w / f"{i}.csv").items():
        models[k] = np.equal.outer(col.to_numpy(), np.unique(col[col > 0]))
    z = shared(t)
    for k, m in models.items():
        assert len(m) == len(t)
    rows = []
    for k, m in models.items():
        p = shared(m)
        mapped = p.any(1)
        multi = m.sum(1) > 1
        double = t.sum(1) > 1
        rows.append(
            dict(
                **meta,
                method=k,
                transfer=objective(absolute(y), m),
                f1=2 * (p & z).sum() / (p.sum() + z.sum()),
                unrelated=mapped[~t.any(1)].mean(),
                overlap_f1=2 * (double & multi).sum() / (multi.sum() + double.sum())
                if double.any()
                else np.nan,
                false_overlap=multi[~double].mean(),
            )
        )
    return rows


if __name__ == "__main__":
    w = Path(sys.argv[1]) / "stress"
    w.mkdir(exist_ok=True)
    for i in range(60):
        np.savetxt(w / f"{i}.tsv", sample(i)[0], delimiter="\t", fmt="%.15g")
    subprocess.run(["Rscript", "--vanilla", "code/wgcna.R", w], check=True)
    with ProcessPoolExecutor(2) as pool:
        rows = sum(pool.map(run, [(w, i) for i in range(60)]), [])
    d = pd.DataFrame(rows)
    d.to_csv("results/simulation.csv", index=False)
    print(
        d.groupby(["mismatch", "method"])[
            ["transfer", "f1", "unrelated", "false_overlap"]
        ].mean()
    )
