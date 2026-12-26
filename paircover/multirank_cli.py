"""Rank gene pairs and audit the original ridge-to-adaptive proposals."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import sha
from .reliable_cli import align
from .multirank import shortlist
from .risk import I, J


def run(source, refs, dest, available=None):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Choose a new output directory")
    genes, mats = align(source, refs)
    keep = np.ones(len(I), bool)
    if available is not None:
        ok = np.isin(
            genes, Path(available).read_text(encoding="utf-8-sig").splitlines()
        )
        keep = ok[I] & ok[J]
    out = shortlist(mats[0], mats[1:], keep)
    dest.mkdir(parents=True)
    idx = out["chosen"]
    pd.DataFrame(
        dict(
            rank=np.arange(1, 101),
            gene1=genes[I[idx]],
            gene2=genes[J[idx]],
            score=out["score"],
            estimated_hit=out["hit"],
        )
    ).to_csv(dest / "shortlist.csv", index=False)
    a, b = out["proposed"], out["incumbent"]
    pd.DataFrame(
        dict(
            entrant1=genes[I[a]],
            entrant2=genes[J[a]],
            incumbent1=genes[I[b]],
            incumbent2=genes[J[b]],
            estimated_loss=out["loss"],
        )
    ).to_csv(dest / "proposal_audit.csv", index=False)
    info = dict(
        eligible=int(keep.sum()),
        candidates=out["size"],
        proposals=len(a),
        note="Risks refer to the original matched proposals, not the final list. There is no budget on replacements.",
        model_sha256={
            k: sha(Path(__file__).with_name(k + ".json"))
            for k in ("tail", "risk", "multirank")
        },
        source_sha256=sha(source),
        reference_sha256=[sha(x) for x in refs],
        available_sha256=None if available is None else sha(available),
    )
    (dest / "diagnostics.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + chr(10)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("references", nargs=10)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--available", help="Optional headerless list, one measurable gene per line"
    )
    args = parser.parse_args()
    run(args.source, args.references, args.out, args.available)


if __name__ == "__main__":
    main()
