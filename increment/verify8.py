from external8 import *


def verify():
    tab = evaluation()
    for key, v in tab.items():
        p = OUT / (
            "external_" + key + (".csv.gz" if key in ("panels", "lists") else ".csv")
        )
        pd.testing.assert_frame_equal(
            v, pd.read_csv(p), rtol=1e-10, atol=1e-10, check_dtype=False
        )
    for row in tab["tests"].itertuples():
        sums = np.array([0.0])
        for v in tab["effects"][row.endpoint].values:
            sums = np.r_[sums, sums + v]
        assert len(sums) == row.total and (sums <= 5e-11).sum() == row.right
    ledger = tab["lists"].pivot(
        index=["block", "project", "direction", "draw"], columns="model", values="edges"
    )
    assert len(ledger) == len(studies()) * 40
    for _, row in ledger.iterrows():
        r, s, a, f, l = (
            set(row[k].split())
            for k in ("ridge", "simple", "admission", "fixed", "matched31")
        )
        assert r & s == r & a and len(s - r) == len(a - r) == len(f - r) == len(l - r)
        assert all(len(x) == 100 for x in [r, s, a, f, l])
    d = tab["panels"]
    assert (d.hits == d.retained + d.new_hits).all()
    assert (d.shortfall == np.maximum(d.ridge_hits - d.hits, 0)).all()
    assert (d.shortfall <= d.quota).all()
    assert (
        d.groupby(["project", "direction", "draw", "budget"]).quota.nunique() == 1
    ).all()
    print(
        "Verified",
        len(d),
        "panel-method rows,",
        len(tab["lists"]),
        "lists,",
        len(tab["tests"]),
        "sign-flip tails.",
    )
    print(tab["tests"].head(4).to_string(index=False))


if __name__ == "__main__":
    verify()
