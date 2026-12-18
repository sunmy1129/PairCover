"""Reconstruct each network independently on matched genes and disjoint reference measurements."""

import sys
from core import (
    Path,
    np,
    pd,
    OUT,
    freeze,
    ORGS,
    source,
    R1,
    R2,
    WCOLS,
    PCOLS,
    categories,
    fits,
    agreement,
    save_rows,
    csvzip,
    summaries,
)
from concurrent.futures import ProcessPoolExecutor


def recover(task):
    w, t, g = task
    genes, x = source(w, g, 300)
    with np.load(t / f"{g}_300.npz") as z:
        ix = z["ix"]
        ids = z["genes"]
        y = z["y"]
    np.testing.assert_array_equal(ids, genes[ix])
    left = x[0][ix]
    rows = []
    metrics = []
    for label, first, second in [("AB", R1, R2), ("BA", R2, R1)]:
        assert set(first).isdisjoint(second)
        a, sa = fits(g, left, [x[i][ix] for i in first])
        b, sb = fits(g, y, [x[i][ix] for i in second])
        for name in PCOLS:
            v, u = a[name], b[name]
            metrics.append(
                dict(
                    organ=g,
                    split=label,
                    method=name,
                    genes=len(ids),
                    status_a=sa[name],
                    status_b=sb[name],
                    **agreement(v, u),
                )
            )
            for k, m in [("geo", v), ("tcga", u)]:
                save_rows(rows, g, label + "_" + k, name, ids, m)
    wa, wb = [pd.read_csv(t / "wgcna" / f"{k}_{g}.csv") for k in ["geo", "tcga"]]
    assert len(wa) == len(wb) == len(ids)
    for name in WCOLS:
        a, b = categories(wa[name].values), categories(wb[name].values)
        metrics.append(
            dict(
                organ=g,
                split="no_refs",
                method=name,
                genes=len(ids),
                status_a="R",
                status_b="R",
                **agreement(a, b),
            )
        )
        for k, m in [("geo", a), ("tcga", b)]:
            save_rows(rows, g, k, name, ids, m)
    print("refitted", g, len(ids), flush=True)
    return rows, metrics


def run(w, t):
    freeze()
    masks = []
    scores = []
    with ProcessPoolExecutor(2) as pool:
        for a, b in pool.map(recover, [(w, t, g) for g in ORGS]):
            masks.extend(a)
            scores.extend(b)
    csvzip(masks, OUT / "refit_memberships.csv.gz")
    s = pd.DataFrame(scores)
    s.to_csv(OUT / "refit_runs.csv", index=False)
    f = s.groupby(["organ", "method"]).agg(
        {
            k: lambda v: v.values.mean()
            for k in [
                "mcc",
                "jaccard",
                "dual_mcc",
                "dual_a",
                "dual_b",
                "both_dual",
                "cover_a",
                "cover_b",
            ]
        }
    )
    f.to_csv(OUT / "refit_scores.csv")
    summary = []
    for k in ["mcc", "jaccard", "dual_mcc"]:
        r = f[k].unstack().reindex(ORGS)
        r["best3"] = r[WCOLS].max(1, skipna=False)
        r.to_csv(OUT / f"refit_{k}.csv")
        controls = [c for c in r if c != "Learn" and not r[c].isna().all()]
        summary += summaries(r, controls, k)
        print(k, r.round(4).to_string())
    pd.DataFrame(summary).to_csv(OUT / "refit_summary.csv", index=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
