"""Write nested, equal-budget decisions with their matched comparator."""

from pathlib import Path
import json, argparse
import pandas as pd
import numpy as np
from .cli import sha
from .reliable_cli import align
from .admission import shortlist, ep


def run(source, refs, out, available=None, k=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    genes, (x, *bank) = align(source, refs)
    mask = np.ones(len(ep.I), bool)
    if available is not None:
        ok = np.isin(
            genes, Path(available).read_text(encoding="utf-8-sig").splitlines()
        )
        mask = ok[ep.I] & ok[ep.J]
    r = shortlist(x, bank, mask, k)
    pool = r["pool"]
    frame = pd.DataFrame(
        dict(
            gene_1=genes[ep.I[pool]],
            gene_2=genes[ep.J[pool]],
            in_ridge=r["old"],
            in_fixed=np.isin(pool, r["fixed"]),
            in_simple=np.isin(pool, r["comparator"]),
            in_selection=np.isin(pool, r["chosen"]),
            ordinary_probability=r["ordinary"],
            augmented_probability=r["enhanced"],
            within_group_score=r["score"],
        )
    )
    selected = (
        frame.iloc[r["idx"]]
        .sort_values(
            ["in_ridge", "within_group_score"], ascending=[False, False], kind="stable"
        )
        .copy()
    )
    selected["within_group_rank"] = selected.groupby("in_ridge").cumcount() + 1
    changed = frame[frame.in_selection != frame.in_simple]
    assert not changed.in_ridge.any()
    meta = {
        "k": r["k"],
        "mode": "natural" if k is None else "explicit",
        "n_candidates": len(pool),
        "n_eligible": int(mask.sum()),
        "different_entrants": len(changed) // 2,
        "source": sha(source),
        "references": [sha(z) for z in refs],
        "mask": sha(available) if available else None,
        "weights": {
            n: sha(Path(__file__).with_name(n + ".json"))
            for n in ("risk", "tail", "admission")
        },
        "note": "Only incoming scores use the additional measurements. Compare within a group. No guarantee applies to actual recovery.",
    }
    out.mkdir(parents=True)
    for filename, tab in [
        ("shortlist", selected),
        ("candidates", frame),
        ("differences", changed),
    ]:
        tab.to_csv(out / (filename + ".csv"), index=False)
    (out / "diagnostics.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("references", nargs=10)
    p.add_argument("--available", help="One measurable gene per line")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--k", type=int, help="Exact substitutions relative to ridge, 0 to 100"
    )
    a = p.parse_args()
    run(a.source, a.references, a.out, a.available, a.k)


if __name__ == "__main__":
    main()
