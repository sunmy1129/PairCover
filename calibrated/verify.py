"""Verify frozen inputs, fitted parameters, per-offer decisions, contrasts and exported tables offline."""

from itertools import combinations
import hashlib, json
from fit_calibration import HERE, ROOT, OUT, pd, np, old, fit, crosscheck
from paircover import risk, calibration
from inference import compute, inputs
from sensitivity import curve


def same(df, name):
    a = pd.read_csv(OUT / (name + ".csv"))
    pd.testing.assert_frame_equal(
        df.rename_axis(columns=None).reset_index(drop=True),
        a,
        check_dtype=False,
        atol=1e-9,
        rtol=1e-9,
    )


def main():
    for line in (HERE / "LOCK.sha256").read_text().splitlines():
        sha, path = line.split("  ")
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha, path
    d, e, s = inputs()
    assert len(d) == 160 and len(s) == 8 and d.groupby("project").size().eq(20).all()
    assert (
        not d.duplicated(["project", "draw"]).any()
        and not e.duplicated(["project", "draw", "position"]).any()
    )
    assert set(s.project) == set(d.project) == set(e.project)
    assert (
        len(set(s.source) | set(s.target)) == 16
        and s.source_n.sum() == 551
        and s.target_n.sum() == 679
    )
    a, b = old()
    assert not (
        set(a.series) | set(pd.read_csv(ROOT / "risk/results/panels.csv").series)
    ) & (set(s.source) | set(s.target))
    trained = calibration.load()
    assert trained == json.loads((OUT / "calibration.json").read_text())
    check = fit(a, b)
    assert check["projects"] == trained["projects"]
    same(crosscheck(a, b), "development")
    for model in ["pooled", "selected", "panel"]:
        assert len(trained[model]) == 13
        for x, y in zip(check[model], trained[model]):
            for key in x:
                np.testing.assert_allclose(x[key], y[key], atol=1e-6, rtol=1e-6)
    for r in d.itertuples():
        v = e[(e.project == r.project) & (e.draw == r.draw)]
        assert len(v) == r.offers and v.retained.sum() == r.retained <= r.offers <= 10
        assert v.change.isin([-1, 0, 1]).all() and (v.position < r.changes).all()
        raw = v[["raw_loss", "raw_tie", "raw_gain"]].values
        for which in ["selected", "pooled"]:
            p = calibration.transform(raw, trained[which])
            np.testing.assert_allclose(
                p, v[[which + "_" + k for k in ["loss", "tie", "gain"]]], atol=1e-10
            )
            idx = risk.select(p)
            assert np.ceil(100 * p[idx, 0]).sum() <= 100
            if which == "selected":
                np.testing.assert_array_equal(idx, np.flatnonzero(v.retained))
                delta = p[:, 2] - p[:, 0]
                # Independently enumerate up to 1024 subsets.
                mask = (np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1
                feasible = mask @ np.ceil(p[:, 0] * 100) <= 100
                np.testing.assert_allclose(
                    delta[idx].sum(), (mask[feasible] @ delta).max(), atol=1e-10
                )
        for key, subset in [
            ("original", v),
            ("revised", v[v.retained]),
            ("prefix", v.iloc[: r.retained]),
        ]:
            assert r.ridge + subset.change.sum() == getattr(r, key)
            assert r.ridge_strict + subset.strict.sum() == getattr(r, key + "_strict")
    tables = compute(d, e, s)
    for name, df in tables.items():
        same(df, name)
    same(curve(d, e), "sensitivity")
    # Project-wise loss differences, computed from the raw binary events again.
    diff = []
    for project in s.project:
        group = e[e.project == project]
        diff.append(
            np.mean(
                [
                    (r.raw_loss - int(r.change < 0)) ** 2
                    - (r.selected_loss - int(r.change < 0)) ** 2
                    for r in group.itertuples()
                ]
            )
        )
    observed = sum(diff)
    null = [
        observed - 2 * sum(z)
        for k in range(len(diff) + 1)
        for z in combinations(diff, k)
    ]
    p = sum(abs(v) >= abs(observed) - 1e-12 for v in null) / len(null)
    assert p == tables["primary"].iloc[0].p
    print(
        "Validated",
        len(s),
        "projects,",
        len(d),
        "panels,",
        len(e),
        "accepted exchanges and all feasible subsets. Exact P =",
        p,
    )


if __name__ == "__main__":
    main()
