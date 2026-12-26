"""Walk through every changed slot for the first forward panel of the first study."""

from common9 import *
from paircover import context_rank as cr
from replay9 import batches


def run():
    info, pool, x, c, chosen, rank, sr, same = next(batches())
    assert info["site"] == "CA1" and info["direction"] == 0 and info["draw"] == 0
    with np.load(OUT / "new.npz") as d:
        genes = d["genes"][0]
    p, q = [cr.predict(x, key) for key in ("full", "mean")]
    z = cr.decide(x[:, 0], c, p, q)
    simple = cr.decide(x[:, 0], c, q, q)
    average = cr.predict(x, "average")
    avg = cr.decide(x[:, 0], c, average, average)
    rows = []
    for ix in range(len(pool)):
        u = pool[ix]
        rows.append(
            dict(
                gene_1=genes[ctx.I[u]],
                gene_2=genes[ctx.J[u]],
                ridge=ix in z["ridge"],
                split=ix in z["idx"],
                marginal=ix in simple["idx"],
                average=ix in avg["idx"],
                eligible=info["eligible"],
                rank=int(rank[ix]),
                hit=rank[ix] <= info["eligible"] // 20,
                sign_agrees=bool(same[ix]),
                spearman_rank=int(sr[ix]),
                study_coverage=x[ix, 45],
                within_stratum_score=z["score"][ix],
            )
        )
    frame = pd.DataFrame(rows).sort_values(
        ["ridge", "within_stratum_score"], ascending=False, ignore_index=True
    )
    path = OUT / "example.csv"
    if "--write" in sys.argv:
        frame.to_csv(path, index=False, float_format="%.14g")
    pd.testing.assert_frame_equal(
        frame,
        pd.read_csv(path, keep_default_na=False),
        rtol=1e-9,
        atol=1e-9,
        check_dtype=False,
    )
    print(frame.groupby(["ridge", "split"]).hit.agg(["sum", "size"]))


if __name__ == "__main__":
    run()
