"""Replay archived candidate designs without downloading any expression data."""

from benchmark_new import *
from new_studies import PROJECTS


def verify():
    with np.load(OUT / "audit.npz", allow_pickle=False) as a:
        data = [a[f"arr_{j}"] for j in range(8)]
    d, e = audit(data)
    assert d.project.nunique() == len(PROJECTS) == len(pd.read_csv(OUT / "studies.csv"))
    assert d.groupby(["model", "project"]).size().eq(20).all()
    for fn, tab in dict(**summarize(d, e), panels=d, proposals=e).items():
        other = pd.read_csv(
            OUT / (fn + (".csv.gz" if fn in ("panels", "proposals") else ".csv"))
        )
        pd.testing.assert_frame_equal(
            other, tab.reset_index(drop=True), rtol=1e-11, atol=1e-12, check_dtype=False
        )
    h = d.groupby(["project", "model"]).hits.mean().unstack()
    f = e.groupby("project").apply(
        lambda v: (
            (v[["pooled", "simplified", "multirank"]].sub(v.harm, axis=0)) ** 2
        ).mean(),
        include_groups=False,
    )
    diffs = dict(
        simple=f.simplified - f.multirank,
        pooled=f.pooled - f.multirank,
        constant=h.multirank - h.constant,
        unrestricted=h.multirank - h.unrestricted,
        ridge=h.multirank - h.ridge,
    )
    test = pd.read_csv(OUT / "tests.csv").set_index("endpoint")
    for k, delta in diffs.items():
        # A sign flip is as favourable iff the sum of the negated subset is <= 0.
        sums = np.array([0.0])
        for z in delta:
            sums = np.concatenate((sums, sums + z))
        assert np.count_nonzero(sums <= 5e-12) == test.loc[k, "right_count"]
        np.testing.assert_allclose(delta.mean(), test.loc[k, "mean"], atol=1e-12)
    print(
        "All forecasts, rankings and summaries reproduced.",
        len(d) // d.model.nunique(),
        "panels,",
        len(e),
        "proposals.",
    )
    print("Five independent subset-sum checks of exact P values passed.")


if __name__ == "__main__":
    verify()
