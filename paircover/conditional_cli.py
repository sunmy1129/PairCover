"""Learned joint replacement risk with a pooled expected-gain floor."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import sha
from .reliable_cli import align
from .conditional import shortlist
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
    p = out["probabilities"]
    base = out["pooled"]
    kept = np.isin(np.arange(len(p)), out["selected"])
    a = out["proposed"]
    b = out["incumbent"]
    net = base[:, 2] - base[:, 0]
    from .risk import select

    info = dict(
        eligible_pairs=int(keep.sum()),
        proposed=len(p),
        retained=int(kept.sum()),
        joint_weight=out["weight"],
        pooled_value=float(net[select(base)].sum()),
        pooled_value_chosen=float(net[kept].sum()),
        joint_predicted_harm=float(p[kept, 0].sum()),
        joint_predicted_gain=float(p[kept, 2].sum()),
        budget_units=int(np.ceil(100 * out["decision"][kept, 0]).sum()),
        max_possible_deficit=int(kept.sum()),
        note="The 90% floor is on the pooled model's expected net gain. Realized gain and harm are unknown. Shortlist order is not a within-list rank.",
        model_sha256={
            k: sha(Path(__file__).with_name(k + ".json"))
            for k in ("tail", "risk", "conditional")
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
            pooled_loss=base[:, 0],
            pooled_gain=base[:, 2],
            decision_loss=out["decision"][:, 0],
            decision_gain=out["decision"][:, 2],
            p_loss=p[:, 0],
            p_tie=p[:, 1],
            p_gain=p[:, 2],
            retained=kept,
        )
    ).to_csv(dest / "exchanges.csv", index=False)
    for name, index in [
        ("shortlist", out["chosen"]),
        ("ridge", raw["baseline"]),
        ("pooled", out["anchor"]),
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
