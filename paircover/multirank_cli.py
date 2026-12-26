"""Rank gene pairs and audit the original ridge-to-adaptive proposals."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import sha
from .reliable_cli import align
from .multirank import shortlist
from .risk import I, J
from .matched import matched_shortlist


def run(source, refs, dest, available=None, *, matched=False):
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
    out = (matched_shortlist if matched else shortlist)(mats[0], mats[1:], keep)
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
        policy="secondary_matched_count" if matched else "primary",
        forecast="secondary_marginal_product" if matched else "primary",
        replacement_count=out.get("changes"),
        note="Forecasts describe the original proposals only. The matched policy and marginal product are exploratory outputs.",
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
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Report the secondary count-matched list and marginal-product diagnostic instead of the primary outputs",
    )
    args = parser.parse_args()
    run(args.source, args.references, args.out, args.available, matched=args.matched)


if __name__ == "__main__":
    main()
