"""Check every external shortlist with the portable public API, independently of the fitted table."""

from concurrent.futures import ProcessPoolExecutor
from external import TASKS, CACHE, OUT, cohorts, refs, I, J, np, pd
from paircover.risk import shortlist


def check(i):
    t = TASKS[i][0]
    cohorts.PROCESSED = CACHE
    x = cohorts.read_cache(t, "src")
    y = cohorts.read_cache(t, "tgt")
    data = pd.read_csv(OUT / "external_decisions.csv")
    sub = data.loc[data.project == t].set_index("draw")
    rng = np.random.default_rng(9906298 + i)
    for d in range(20):
        src = x.iloc[:, rng.permutation(x.shape[1])[:20]]
        genes = src.var(axis=1).nlargest(300).index.sort_values()
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        out = shortlist(
            src.loc[genes].values, [r.loc[genes].values for r in refs()], keep
        )
        z = y.loc[genes[ok]].T.corr().values[np.triu_indices(ok.sum(), 1)]
        truth = set(
            np.flatnonzero(keep)[np.argsort(-abs(z), kind="stable")[: len(z) // 20]]
        )
        assert len(set(out["chosen"])) == 100
        for name, field in [
            ("chosen", "risk"),
            ("baseline", "ridge"),
            ("adaptive", "adaptive"),
        ]:
            assert len(truth.intersection(out[name])) == sub.loc[d, field]
        assert len(out["selected"]) == sub.loc[d, "swaps"]
        np.testing.assert_allclose(
            out["panel_risk"], sub.loc[d, "panel_risk"], atol=1e-10
        )
    print(t, "passed all 20 portable predictions", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(check, range(3)))
