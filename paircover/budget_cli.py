"""Rank 100 pairs with the same number of replacements as the reference rule."""

from pathlib import Path
import argparse, json
import pandas as pd
import numpy as np
from .cli import sha
from .reliable_cli import align
from .budget import I, J, shortlist, WEIGHTS


def run(source, refs, out, available=None, k=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    genes, (x, *bank) = align(source, refs)
    mask = np.ones(len(I), bool)
    if available is not None:
        ok = np.isin(
            genes, Path(available).read_text(encoding="utf-8-sig").splitlines()
        )
        mask = ok[I] & ok[J]
    res = shortlist(x, bank, mask, k)
    pool = res["pool"]
    frame = pd.DataFrame(
        dict(
            gene_1=genes[I[pool]],
            gene_2=genes[J[pool]],
            in_ridge=res["old"],
            in_fixed=res["keep"],
            in_selection=res["selected"],
            hit_estimate=res["probability"],
            center=res["center"],
            radius=res["radius"],
            decision_score=res["score"],
        )
    )
    chosen = frame.iloc[res["idx"]].copy()
    chosen["within_stratum_rank"] = chosen.groupby("in_ridge").cumcount() + 1
    chosen = chosen.sort_values(
        ["in_ridge", "within_stratum_rank"], ascending=[False, True]
    )
    assert len(chosen) == 100 and (~chosen.in_ridge).sum() == res["k"]
    meta = dict(
        k=res["k"],
        mode="matched" if k is None else "fixed quota",
        candidates=len(pool),
        eligible=int(mask.sum()),
        weights=WEIGHTS,
        departures_from_fixed=int((res["selected"] & ~res["keep"]).sum()),
        worst_case_score_change=res["proxy_bound"],
        note="The bound applies only to surrogate scores in the specified box. The list has separate ranks within ridge incumbents and newcomers. No guarantee applies to actual hits.",
        source=sha(source),
        references=[sha(v) for v in refs],
        available=sha(available) if available else None,
        models={
            n: sha(Path(__file__).with_name(n + ".json"))
            for n in ["tail", "risk", "budget"]
        },
    )
    out.mkdir(parents=True)
    chosen.to_csv(out / "shortlist.csv", index=False)
    frame.to_csv(out / "candidates.csv", index=False)
    (out / "diagnostics.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("references", nargs=10)
    p.add_argument(
        "--available", help="Optional file of measurable gene names, one per line"
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--k", type=int, help="Optional explicit count for both lists, 0 through 100"
    )
    a = p.parse_args()
    run(a.source, a.references, a.out, a.available, a.k)


if __name__ == "__main__":
    main()
