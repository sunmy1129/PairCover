"""Apply PairCover to a processed gene-by-sample CSV using the frozen GEO study caches."""

from common9 import *
from intake9 import refs
from paircover import context_rank as cr
import argparse


def nominate(x, k=None, assay=None):
    if x.shape[1] != 20 or not x.index.is_unique or not np.isfinite(x.values).all():
        raise ValueError("Require unique genes and 20 finite source profiles")
    x = x.loc[x.index.isin(refs()[0].index)].sort_index()
    s = x.values
    pos = np.sort(np.argsort(-s.var(1), kind="stable")[:300])
    genes = x.index[pos]
    if len(pos) != 300 or np.any(s[pos].std(axis=1) < 1e-12):
        raise ValueError("Need 300 variable genes shared with the fixed reference bank")
    mask = None
    if assay is not None:
        ok = genes.isin(assay)
        mask = ok[ctx.I] & ok[ctx.J]
    b = [v.loc[genes].values for v in refs()]
    # The library uses centred, row-normalized profiles. Zero rows denote missing genes.
    choice = cr.shortlist(s[pos], b, panels(genes), mask, k)
    j = choice["chosen"]
    inc = choice["old"][choice["idx"]]
    return pd.DataFrame(
        dict(
            gene_1=genes[ctx.I[j]],
            gene_2=genes[ctx.J[j]],
            stratum=np.where(inc, "retained", "admitted"),
            within_stratum_score=choice["score"][choice["idx"]],
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--assay",
        type=Path,
        help="Optional plain-text list of measurable genes, one per line",
    )
    cli.add_argument("--k", type=int)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new output filename")
    assay = args.assay.read_text().splitlines() if args.assay else None
    nominate(pd.read_csv(args.source, index_col=0).astype(float), args.k, assay).to_csv(
        args.out, index=False
    )
