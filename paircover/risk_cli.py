"""Estimate the risk of replacing matched ridge nominations and return 100 distinct pairs."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import sha
from .reliable_cli import align
from .risk import I, J, shortlist


def run(source, refs, dest, available=None):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Choose a new output directory")
    genes, mats = align(source, refs)
    keep = np.ones(len(I), bool)
    if available is not None:
        measured = set(Path(available).read_text(encoding="utf-8-sig").splitlines())
        ok = np.isin(genes, list(measured))
        keep = ok[I] & ok[J]
    out = shortlist(mats[0], mats[1:], keep)
    sel = out["selected"]
    proposal = out["proposed"]
    old = out["incumbent"]
    p = out["probabilities"]
    chosen = out["chosen"]
    assert len(np.unique(chosen)) == 100 and keep[chosen].all()
    table = pd.DataFrame(
        dict(
            gene1=genes[I[chosen]],
            gene2=genes[J[chosen]],
            in_ridge=np.isin(chosen, out["baseline"]),
            in_adaptive=np.isin(chosen, out["adaptive"]),
        )
    )
    decision = pd.DataFrame(
        dict(
            in_gene1=genes[I[proposal]],
            in_gene2=genes[J[proposal]],
            out_gene1=genes[I[old]],
            out_gene2=genes[J[old]],
            p_loss=p[:, 0],
            p_tie=p[:, 1],
            p_gain=p[:, 2],
            selected=np.isin(np.arange(len(old)), sel),
        )
    )
    info = dict(
        eligible_pairs=int(keep.sum()),
        proposals=len(old),
        selected=len(sel),
        estimated_probability_full_adaptive_below_ridge=out["panel_risk"],
        estimated_harmful_swaps=float(p[sel, 0].sum()),
        estimated_helpful_swaps=float(p[sel, 2].sum()),
        deterministic_max_deficit_vs_ridge=len(sel),
        note="Estimates are uncalibrated under shift. The count bound applies to binary hits on the same eligible pairs.",
        model_sha256={
            k: sha(Path(__file__).with_name(k + ".json")) for k in ("risk", "tail")
        },
        source_sha256=sha(source),
        references_sha256=[sha(x) for x in refs],
        availability_sha256=None if available is None else sha(available),
    )
    dest.mkdir(parents=True)
    table.to_csv(dest / "shortlist.csv", index=False)
    decision.to_csv(dest / "exchanges.csv", index=False)
    r = out["baseline"]
    pd.DataFrame(dict(gene1=genes[I[r]], gene2=genes[J[r]])).to_csv(
        dest / "ridge.csv", index=False
    )
    (dest / "diagnostics.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source")
    ap.add_argument("references", nargs=10)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--available",
        help="Optional assay gene list, one identifier per line without a header",
    )
    args = ap.parse_args()
    run(args.source, args.references, args.out, args.available)


if __name__ == "__main__":
    main()
