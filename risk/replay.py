"""Rebuild feature tables with the public predictor on one real panel in every archived project."""

from concurrent.futures import ProcessPoolExecutor
from extract import TASKS, WORK, cohorts, refs, np, pd, I, J, HERE, verify_lock
from paircover.risk import describe, load, scores, shortlist, EXCHANGE


def check(it):
    i, g = it
    t, _, group = TASKS[i]
    cohorts.PROCESSED = (
        WORK / "ready" if group == "later" else cohorts.WORK / "processed"
    )
    src = cohorts.read_cache(t, "src")
    y = cohorts.read_cache(t, "tgt")
    view = src.iloc[
        :, np.random.default_rng(9906270 + i).permutation(src.shape[1])[:20]
    ]
    genes = view.var(axis=1).nlargest(300).index.sort_values()
    values = view.loc[genes].values
    bank = [v.loc[genes].values for v in refs()]
    valid = genes.isin(y.index)
    keep = valid[I] & valid[J]
    ev = scores(values, bank, load()["fixed_weight"])
    r, a, new, old, d, c = describe(ev, keep)
    np.testing.assert_allclose(d, g, rtol=1e-7, atol=1e-8)
    assert len(set(new) & set(old)) == 0
    if group == "later":
        out = shortlist(values, bank, keep)
        yy = abs(np.corrcoef(y.loc[genes[valid]].values))[
            np.triu_indices(valid.sum(), 1)
        ]
        truth = set(
            np.flatnonzero(keep)[np.argsort(-yy, kind="stable")[: len(yy) // 20]]
        )
        table = pd.read_csv(HERE / "results/decisions.csv")
        rec = table[
            (table.project == t) & (table.draw == 0) & (table["mode"] == "later")
        ].iloc[0]
        assert len(truth.intersection(out["chosen"])) == rec.risk
        assert len(out["selected"]) == rec.swaps
        np.testing.assert_allclose(out["panel_risk"], rec.panel_risk, atol=1e-9)
    print(t, flush=True)


if __name__ == "__main__":
    from fit import read

    verify_lock()
    p, e = read()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                check,
                [
                    (i, e[(e.project == t) & (e.draw == 0)][list(EXCHANGE)].values)
                    for i, (t, *_) in enumerate(TASKS)
                ],
            )
        )
