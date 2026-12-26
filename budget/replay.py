"""Validate the public API from expression matrices, with pandas target correlations."""

from validate import *


def replay(i):
    project = studies()[i][0]
    cohorts.PROCESSED = WORK
    x, y = [cohorts.read_cache(project, s) for s in ("src", "tgt")]
    draws = (
        pd.read_csv(OUT / "panels.csv.gz")
        .query("project==@project and budget=='natural'")
        .set_index(["draw", "model"])
    )
    ledger = (
        pd.read_csv(OUT / "lists.csv.gz")
        .query("project==@project")
        .set_index(["draw", "model"])
    )
    rng = np.random.default_rng(SEED + i)
    for j in range(20):
        sub = x.iloc[:, rng.permutation(x.shape[1])[:20]]
        genes = sub.var(axis=1).nlargest(300).index.sort_values()
        ok = genes.isin(y.index)
        mask = ok[I] & ok[J]
        res = budget.shortlist(
            sub.loc[genes].values, [r.loc[genes].values for r in refs()], mask
        )
        r = y.loc[genes[ok]].T.corr().to_numpy()[np.triu_indices(ok.sum(), 1)]
        assert np.isfinite(r).all()
        order = np.flatnonzero(mask)[np.argsort(-np.abs(r), kind="stable")]
        for name, output in [
            ("ridge", "baseline"),
            ("fixed", "fixed"),
            ("proposed", "chosen"),
        ]:
            idx = res[output]
            assert len(set(idx)) == 100 and mask[idx].all()
            assert (
                " ".join(map(str, sorted(idx))) == ledger.loc[(j, name), "edge_indices"]
            )
            for cutoff, key in [(20, "hits"), (100, "strict")]:
                assert (
                    np.isin(idx, order[: len(order) // cutoff]).sum()
                    == draws.loc[(j, name), key]
                ), (project, j, name, key)
    print(project, "passed", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("BUDGET_JOBS", "5"))) as pool:
        list(pool.map(replay, range(len(studies()))))
