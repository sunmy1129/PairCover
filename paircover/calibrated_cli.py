"""Apply project-balanced recalibration on the proposals accepted by PairCover rc3."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import sha
from .reliable_cli import align
from .calibration import shortlist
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
    raw = out["raw"]
    ix = raw["selected"]
    p = out["probabilities"]
    kept = np.isin(ix, out["selected"])
    a = raw["proposed"][ix]
    b = raw["incumbent"][ix]
    info = dict(
        eligible_pairs=int(keep.sum()),
        proposed=len(raw["proposed"]),
        raw_changes=len(ix),
        retained=int(kept.sum()),
        original_panel_risk=raw["panel_risk"],
        calibrated_panel_risk=out["panel_risk"],
        estimated_harm_before=float(raw["probabilities"][ix, 0].sum()),
        revised_estimate_same_set=float(p[:, 0].sum()),
        estimated_harm_after=float(p[kept, 0].sum()),
        max_possible_deficit=int(kept.sum()),
        note="Panel risk concerns full adaptation. The probability budget is an estimate. The set difference bounds the hit deficit on the same eligible pairs.",
        model_sha256={
            k: sha(Path(__file__).with_name(k + ".json"))
            for k in ("tail", "risk", "calibration")
        },
        source_sha256=sha(source),
        reference_sha256=[sha(x) for x in refs],
        available_sha256=None if available is None else sha(available),
    )
    dest.mkdir(parents=True)
    pd.DataFrame(
        dict(
            entrant1=genes[I[a]],
            entrant2=genes[J[a]],
            incumbent1=genes[I[b]],
            incumbent2=genes[J[b]],
            original_loss=raw["probabilities"][ix, 0],
            p_loss=p[:, 0],
            p_tie=p[:, 1],
            p_gain=p[:, 2],
            retained=kept,
        )
    ).to_csv(dest / "exchanges.csv", index=False)
    for name, index in [
        ("shortlist", out["chosen"]),
        ("ridge", raw["baseline"]),
        ("original", raw["chosen"]),
    ]:
        assert len(np.unique(index)) == 100 and keep[index].all()
        pd.DataFrame(dict(gene1=genes[I[index]], gene2=genes[J[index]])).to_csv(
            dest / (name + ".csv"), index=False
        )
    (dest / "diagnostics.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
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
