"""Use the public prediction API and independent pandas calculation of target correlations."""

from extract_edges import *
from new_studies import PROJECTS
from paircover.matched import matched_shortlist as shortlist


def replay(i):
    project = PROJECTS[i][0]
    cohorts.PROCESSED = WORK
    x, y = (cohorts.read_cache(project, s) for s in ["src", "tgt"])
    draws = (
        pd.read_csv(OUT / "panels.csv.gz")
        .query("project==@project and model=='same_count'")
        .set_index("draw")
    )
    ledger = pd.read_csv(OUT / "proposals.csv.gz").query("project==@project")
    rng = np.random.default_rng(4817210 + i)
    assert len(draws) == 20
    for j in range(20):
        sub = x.iloc[:, rng.permutation(x.shape[1])[:20]]
        genes = sub.var(axis=1).nlargest(300).index.sort_values()
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        res = shortlist(
            sub.loc[genes].values, [r.loc[genes].values for r in refs()], keep
        )
        eligible = np.flatnonzero(keep)
        r = y.loc[genes[ok]].T.corr().to_numpy()[np.triu_indices(ok.sum(), 1)]
        assert np.isfinite(r).all() and len(r) == len(eligible)
        top = eligible[np.argsort(-np.abs(r), kind="stable")]
        idx = res["chosen"]
        assert len(set(idx)) == 100 and keep[idx].all()
        assert res["size"] == draws.loc[j, "pool"]
        assert res["changes"] == draws.loc[j, "changes"]
        assert (
            len(set(idx) - set(res["baseline"]))
            == len(set(res["fixed"]) - set(res["baseline"]))
            == res["changes"]
        )
        part = ledger[ledger.draw == j]
        for cutoff, suffix in [(20, "hits"), (100, "strict")]:
            hit = np.isin(np.arange(len(I)), top[: len(top) // cutoff])
            assert hit[idx].sum() == draws.loc[j, suffix], (project, j, suffix)
            if cutoff == 20:
                np.testing.assert_array_equal(
                    hit[res["incumbent"]] & ~hit[res["proposed"]], part.harm
                )
        np.testing.assert_allclose(res["loss"], part.marginal, atol=1e-10, rtol=0)
    print(project, "20 panels passed", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("MULTI_JOBS", "5"))) as pool:
        list(pool.map(replay, range(len(PROJECTS))))
