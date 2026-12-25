"""Recompute all 160 external panels through the public API and a second correlation implementation."""

from concurrent.futures import ProcessPoolExecutor
from fit_calibration import OUT, np, pd
from datasets import TASKS, WORK, cohorts, refs
from paircover.calibration import shortlist
from paircover.risk import I, J


def replay(i):
    project = TASKS[i][0]
    cohorts.PROCESSED = WORK
    x, y = (cohorts.read_cache(project, s) for s in ["src", "tgt"])
    draws = pd.read_csv(OUT / "draws.csv").query("project==@project").set_index("draw")
    ledger = pd.read_csv(OUT / "exchanges.csv").query("project==@project")
    rng = np.random.default_rng(24012700 + i)
    assert len(draws) == 20
    for j in range(20):
        sub = x.iloc[:, rng.permutation(x.shape[1])[:20]]
        genes = sub.var(axis=1).nlargest(300).index.sort_values()
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        res = shortlist(
            sub.loc[genes].values, [r.loc[genes].values for r in refs()], keep
        )
        old = res["raw"]
        eligible = np.flatnonzero(keep)
        r = y.loc[genes[ok]].T.corr().to_numpy()[np.triu_indices(ok.sum(), 1)]
        assert np.isfinite(r).all() and len(r) == len(eligible)
        top = eligible[np.argsort(-np.abs(r), kind="stable")]
        for cutoff, suffix in [(20, ""), (100, "_strict")]:
            hit = np.isin(np.arange(len(I)), top[: len(top) // cutoff])
            for method, idx in [
                ("ridge", old["baseline"]),
                ("adaptive", old["adaptive"]),
                ("original", old["chosen"]),
                ("revised", res["chosen"]),
            ]:
                assert len(set(idx)) == 100 and keep[idx].all()
                assert hit[idx].sum() == draws.loc[j, method + suffix], (
                    project,
                    j,
                    method,
                    suffix,
                )
            c = hit[old["proposed"]].astype(int) - hit[old["incumbent"]]
            part = ledger[ledger.draw == j]
            np.testing.assert_array_equal(
                c[old["selected"]], part["change" if not suffix else "strict"]
            )
        np.testing.assert_array_equal(
            res["selected"], part[part.retained == 1].position
        )
        np.testing.assert_allclose(
            res["probabilities"][:, 0], part.selected_loss, atol=1e-9
        )
        np.testing.assert_allclose(
            res["panel_risk"], draws.loc[j, "new_panel"], atol=1e-9
        )
    print(project, "20 panels passed", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(replay, range(len(TASKS))))
