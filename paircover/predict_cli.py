"""Fit the calibrated coexpression model to a source and separate historical studies."""

from pathlib import Path
import argparse, json
from hashlib import sha256
import numpy as np
import pandas as pd
from .cli import read, sha
from .predict import FEATURES, stack, source_seed, project, affinity
from .ranking import adjusted
from . import _unit


def save(source, references, dest, n=300):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    if len(references) < 2 or n not in (300, 1000):
        raise ValueError("Specify 300 or 1000 genes and at least two reference studies")
    paths = [source, *references]
    panels = [read(x) for x in paths]
    genes = panels[0].index
    for a in panels[1:]:
        genes = genes.intersection(a.index)
    if len(genes) < n:
        raise ValueError("Too few common genes")
    ids = sorted(panels[0].loc[genes].sort_index().var(axis=1).nlargest(n).index)
    X = [x.loc[ids].to_numpy() for x in panels]
    seen = set()
    for a in X:
        for c in a.T:
            h = sha256(np.ascontiguousarray(c, dtype="<f8").tobytes()).digest()
            if h in seen:
                raise ValueError("Training columns repeated across or within datasets")
            seen.add(h)
    w = json.loads(Path(__file__).with_name("weights.json").read_text())
    if tuple(w["features"]) != FEATURES:
        raise ValueError("Wrong coefficient order")
    b = w["weights"][str(n)]
    x = X[0]
    u = _unit(x)
    spike = float(
        np.linalg.eigvalsh(u.T @ u if x.shape[1] < n else u @ u.T)[-1]
        / (1 + np.sqrt(n / (x.shape[1] - 1))) ** 2
    )
    q = stack(x, X[1:])
    seed = source_seed(q)
    a = affinity(q, b)
    if spike <= 1.05 or seed.shape[1] == 0:
        raise ValueError("Insufficient source structure for this estimator")
    r = project(a, seed)
    meta = dict(
        model="Learn",
        status=r.status,
        start=r.start,
        trace=r.trace,
        genes=n,
        samples=[m.shape[1] for m in X],
        coverage=float(r.cover.any(1).mean()),
        modules=r.k,
        coefficients=b,
        training_sha256=[sha(p) for p in paths],
        spike_ratio=spike,
        reference_count=len(references),
        reference_count_differs_from_benchmark=len(references) != 10,
    )
    dest.mkdir(parents=True)
    pd.DataFrame(
        r.cover.astype(int), index=ids, columns=[f"M{k + 1:03}" for k in range(r.k)]
    ).to_csv(dest / "membership.csv", index_label="gene")
    ij = np.triu_indices(n, 1)
    local = adjusted(q.mean(0))[ij]
    names = np.asarray(ids)
    pd.DataFrame(
        dict(
            gene_a=names[ij[0]],
            gene_b=names[ij[1]],
            predicted_direction=a[ij],
            local_signed=local,
        )
    ).to_csv(
        dest / "pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    (dest / "audit.json").write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
    return meta


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--expression", type=Path, required=True)
    cmd.add_argument("--reference", type=Path, action="append", required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--genes", type=int, choices=[300, 1000], default=300)
    a = cmd.parse_args()
    try:
        result = save(a.expression, a.reference, a.out, a.genes)
    except (OSError, ValueError) as e:
        cmd.error(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
