"""Independent audit of exported metrics, folds and replacement constraints."""

from common import OUT, ROOT, np, pd, json
from paircover.reliable import GRID, calibrate


def check(pilot):
    folder = OUT / "pilot" if pilot else OUT
    locked = (
        ROOT / "results/pilot/reliable.json"
        if pilot
        else ROOT.parent / "paircover/reliable.json"
    )
    model = json.loads(locked.read_text())
    refit = json.loads((folder / "reliable.json").read_text())
    cal = pd.read_csv(folder / "calibration.csv")
    assert len(cal) == 6 * 3 * 20 * 5
    for n, m in model["models"].items():
        for name, v in m.items():
            np.testing.assert_allclose(
                refit["models"][n][name], v, rtol=1e-4, atol=1e-6
            )
        t = cal[cal.n == int(n)].pivot(
            index=["task", "draw"], columns="alpha", values="gain"
        )
        assert (
            t.shape == (120, 5) and calibrate(t[list(GRID)].values) == m["multiplier"]
        )
    df = pd.read_csv(folder / "draws.csv")
    ids = ["group", "task", "n", "draw", "shifted"]
    assert len(df) == (11000 if pilot else 19600)
    assert not df.duplicated(ids + ["method"]).any()
    assert (df.strict <= df.hits).all() and df.hits.between(0, 100).all()
    cols = ["group", "shifted", "n", "method"]
    local = df[df.method == "local"][ids + ["hits"]].rename(columns={"hits": "anchor"})
    assert local.groupby(["task", "n", "draw"]).anchor.nunique().max() == 1
    v = df.merge(local, on=ids, validate="many_to_one")
    v["delta"] = v.hits - v.anchor
    v["loss"] = (-v.delta).clip(lower=0)
    v["decline"] = (v.delta < 0).astype(float)
    metrics = ["hits", "strict", "correlation", "delta", "loss", "decline"]
    by_task = v.groupby(cols + ["task"])[metrics].mean()
    stats = by_task.groupby(level=list(range(4))).mean()
    out = pd.read_csv(folder / "summary.csv").set_index(cols).sort_index()
    pd.testing.assert_frame_equal(
        stats, out[metrics], check_exact=False, atol=1e-9, rtol=1e-9
    )
    if not pilot:
        assert set(df[df.group == "holdout"].task) == {"breast2", "medulloblastoma2"}
        assert set(df[df.group == "sensitivity"].task) == {"ovarian"}
        for cap in [10, 25, 50, 100]:
            c = v[v.method == f"cap{cap}"]
            assert (c.changed <= cap * c.agreement + 1e-7).all()
            assert (c.delta.abs() <= c.changed).all()
            assert c.correlation.isna().all()
        diag = pd.read_csv(folder / "diagnostic_draws.csv")
        r = (
            diag[diag.method == "full"]
            .set_index(["task", "draw", "shifted"])
            .hits.sort_index()
        )
        b = (
            df[(df.method == "cap50") & (df.n == 20)]
            .set_index(["task", "draw", "shifted"])
            .hits.sort_index()
        )
        pd.testing.assert_series_equal(r, b)
        print("Checked", len(r), "independently recomputed primary and stress lists")
    print("pilot" if pilot else "revised", len(df), "records audited")


if __name__ == "__main__":
    check(True)
    check(False)
