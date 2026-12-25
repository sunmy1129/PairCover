"""Predict a transferable shortlist from 20 discovery samples and ten reference studies."""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from .cli import sha
from .reliable_cli import align
from .tail import rank


def run(source, refs, dest, include_stability=False):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Choose a new output directory")
    genes, matrices = align(source, refs)
    scores, meta = rank(matrices[0], matrices[1:])
    if include_stability:
        from .stability import adaptive

        scores["adaptive"], meta["source_stability"] = adaptive(
            matrices[0], matrices[1:], scores
        )
    i, j = np.triu_indices(300, 1)
    df = pd.DataFrame(dict(gene1=genes[i], gene2=genes[j], **scores))
    for key in scores:
        order = np.argsort(-scores[key], kind="stable")
        df[key + "_rank"] = np.argsort(order) + 1
    df = df.sort_values("protected_rank")
    out = df.iloc[:100]
    meta.update(
        source_sha256=sha(source),
        reference_sha256=[sha(p) for p in refs],
        model_sha256=sha(Path(__file__).with_name("tail.json")),
        replaced=int((out.local_rank > 100).sum()),
        samples=20,
        genes=300,
    )
    dest.mkdir(parents=True)
    df.to_csv(dest / "pairs.csv", index=False)
    out.to_csv(dest / "shortlist.csv", index=False)
    if include_stability:
        df.sort_values("adaptive_rank").head(100).to_csv(
            dest / "exploratory_shortlist.csv", index=False
        )
    (dest / "diagnostics.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("references", nargs=10)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--include-stability",
        action="store_true",
        help="Also report an exploratory split-half ranking, separately",
    )
    a = p.parse_args()
    run(a.source, a.references, a.out, a.include_stability)


if __name__ == "__main__":
    main()
