"""No target measurements are used to choose a panel or construct its models."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from reference import bank
from panel import load, platform, panel

spec = json.loads(Path("code/design.json").read_text())
old = json.loads(Path("code/old_pairs.json").read_text())
out = Path("results")


def save(folder, organ, x, refs, y=None):
    folder.mkdir(exist_ok=True, parents=True)
    for size in (300, 1000):
        path = folder / f"forward_{size}_{organ}"
        genes, X = panel(x, refs, size)
        if y is not None:
            ix = np.isin(genes, y.index)
            payload = {"ix": ix, "y": y.loc[genes[ix]].values}
        else:
            payload = {}
        np.savez(
            path.with_suffix(".npz"),
            genes=genes,
            **payload,
            **{f"x{i}": v for i, v in enumerate(X)},
        )
        if y is None:
            np.savetxt(path.with_suffix(".tsv"), X[0], fmt="%.15g", delimiter="\t")
            np.savetxt(
                path.with_suffix(".layers"),
                np.column_stack(X),
                fmt="%.15g",
                delimiter="\t",
            )
            np.savetxt(path.with_suffix(".sizes"), [v.shape[1] for v in X], fmt="%d")


def prepare(w, stage, only=None):
    refs, hashes = bank(w / "inputs")
    gps = {
        p: platform(w / "inputs" / fn)
        for p, fn in [
            ("GPL570", "GPL570.annot.gz"),
            ("GPL96", "GPL96.annot.gz"),
            ("GPL13667", "GPL13667.head.gz"),
        ]
    }
    seen = set(Path("code/development_ids.txt").read_text().splitlines())
    previous = {}
    records = []
    samples = []
    for organ, s, t, ns, nt in old["pairs"]:
        if stage == "sources" and organ not in ["gastric", "kidney"]:
            continue
        x, rx, ax = load(s, ns, w, gps, seen, hashes)
        previous[s] = (x, rx, ax)
        if stage != "sources":
            y, *_ = load(t, nt, w, gps, seen, hashes)
            if stage == "development":
                save(w / "old", organ, x, refs, y)
    if stage == "development":
        return
    if stage != "sources":
        assert seen.issuperset(pd.read_csv("code/previous_samples.csv").array)
    else:
        seen.update(pd.read_csv("code/previous_samples.csv").array)
    for organ, s, t, ns, nt in spec["pairs"]:
        if only and organ not in only:
            continue
        x, r, i = previous[s] if s in previous else load(s, ns, w, gps, seen, hashes)
        folder = w / organ
        if stage == "sources":
            save(folder, organ, x, refs)
        else:
            y, v, j = load(t, nt, w, gps, seen, hashes)
            records.extend([r, v])
            samples.extend(i + j)
            for size in [300, 1000]:
                path = folder / f"forward_{size}_{organ}"
                with np.load(path.with_suffix(".npz")) as pack:
                    genes = pack["genes"]
                    assert np.array_equal(x.loc[genes].values, pack["x0"])
                ix = np.isin(genes, y.index)
                np.savez(
                    path.with_suffix(".target.npz"), ix=ix, y=y.loc[genes[ix]].values
                )
                print(organ, size, ix.sum(), flush=True)
    if stage == "targets":
        pd.DataFrame(records).to_csv(out / "cohorts.csv", index=False)
        pd.DataFrame(samples, columns=["cohort", "array", "included"]).to_csv(
            out / "arrays.csv", index=False
        )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
