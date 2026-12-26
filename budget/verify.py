"""Offline replay of decisions, exact tests, budgets and tabulated effects."""

from validate import *


def check():
    d, idx = evaluate()
    tables = summarize(d)
    for name, frame in dict(panels=d, lists=idx, **tables).items():
        file = name + (".csv.gz" if name in ("panels", "lists") else ".csv")
        pd.testing.assert_frame_equal(
            frame, pd.read_csv(OUT / file), check_dtype=False, rtol=1e-10, atol=1e-10
        )
    assert len(d) == len(studies()) * 20 * 42
    assert (d.hits == d.retained_hits + d.new_hits).all()
    assert (d.shortfall == np.maximum(d.lost - d.new_hits, 0)).all()
    assert (d.shortfall <= d.changes).all()
    assert (d.loc[d.model == "proposed", "proxy"] >= -1e-9).all()
    paired = d[~d.model.isin(["ridge", "unrestricted"])]
    assert (paired.changes == paired.quota).all()
    assert (paired.groupby(["project", "draw", "budget"]).quota.nunique() == 1).all()
    for tag in BUDGETS[1:]:
        assert (paired.loc[paired.budget == str(tag), "quota"] == tag).all()
    for row in tables["tests"].itertuples():
        v = tables["effects"][row.endpoint].to_numpy()
        sums = np.array([0.0])
        for a in v:
            sums = np.r_[sums, sums + a]
        assert np.count_nonzero(sums <= 5e-12) == row.right_count
        assert row.one_sided == row.right_count / len(sums)
    print(
        "Verified",
        len(d),
        "panel-method results,",
        len(idx),
        "lists and",
        len(tables["tests"]),
        "exact contrasts",
    )
    print(tables["tests"].head(2).to_string(index=False))


if __name__ == "__main__":
    check()
