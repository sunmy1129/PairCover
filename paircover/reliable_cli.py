"""Rank candidate gene pairs with no outcome data."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import read, sha
from .reliable import rank


def align(source, refs):
    frames = [read(p) for p in [source, *refs]]
    genes = frames[0].index
    for frame in frames[1:]:
        genes = genes.intersection(frame.index)
    if len(genes) < 300:
        raise ValueError("At least 300 common genes required")
    genes = (
        frames[0]
        .loc[genes]
        .sort_index()
        .var(axis=1)
        .nlargest(300)
        .index.sort_values()
        .to_numpy()
    )
    matrices = [f.loc[genes].to_numpy() for f in frames]
    seen = set()
    for x in matrices:
        for col in x.T:
            key = np.asarray(col, dtype="<f8").tobytes()
            if key in seen:
                raise ValueError("Duplicate expression column")
            seen.add(key)
    return genes, matrices


def run(source, refs, dest, cap=50):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Choose a new output directory")
    genes, matrices = align(source, refs)
    p = rank(matrices[0], matrices[1:])
    hits = p.select(cap=cap)
    local = p.scores["local"]
    guarded = p.scores["guarded"]
    base = np.argsort(-local, kind="stable")[:100]
    i, j = np.triu_indices(300, 1)
    df = pd.DataFrame(
        dict(
            gene1=genes[i],
            gene2=genes[j],
            local=local,
            transfer=p.scores["transfer"],
            guarded=guarded,
            local_top100=np.isin(np.arange(len(local)), base),
            selected=np.isin(np.arange(len(local)), hits),
        )
    )
    info = dict(
        model_sha256=sha(Path(__file__).with_name("reliable.json")),
        source_sha256=sha(source),
        reference_sha256=[sha(f) for f in refs],
        alignment_z=p.alignment,
        agreement=p.agreement,
        transfer_fraction=p.fraction,
        cap=cap,
        effective_budget=int(cap * p.agreement),
        replaced=int((~np.isin(hits, base)).sum()),
        samples=matrices[0].shape[1],
    )
    dest.mkdir(parents=True)
    df.iloc[hits].to_csv(dest / "shortlist.csv", index=False)
    df.sort_values("guarded", ascending=False, kind="stable").to_csv(
        dest / "pairs.csv", index=False
    )
    (dest / "diagnostics.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("source")
    args.add_argument("references", nargs=10)
    args.add_argument("--out", required=True)
    args.add_argument("--cap", type=int, default=50)
    a = args.parse_args()
    run(a.source, a.references, a.out, a.cap)


if __name__ == "__main__":
    main()
