"""Post hoc attribution for the frozen 31-study score. No refitting, no significance tests."""

from common8 import *


def historical_rows():
    frames = []
    for stage, path in enumerate(
        [
            "multirank/results/panels.csv.gz",
            "budget/results/panels.csv.gz",
            "increment/results/external_panels.csv.gz",
        ],
        1,
    ):
        df = pd.read_csv(ROOT / path)
        if stage == 1:
            df = df.rename(columns={"changes": "quota", "added": "new_hits"})
            df["model"] = df.model.replace(
                dict(same_count="matched31", constant="fixed")
            )
            df["ridge_hits"] = df.hits + df.displaced - df.new_hits
        else:
            df = df[df.budget == "natural"].copy()
        if stage < 3:
            df["block"] = df.project
            df["direction"] = "ab"
        if stage == 2:
            df = df.merge(
                df.loc[df.model == "ridge", ["project", "draw", "hits"]].rename(
                    columns={"hits": "ridge_hits"}
                ),
                on=["project", "draw"],
                validate="many_to_one",
            )
        df = df[df.model.isin(["fixed", "matched31"])]
        ix = ["block", "project", "direction", "draw"]

        def part(key):
            return df[df.model == key].set_index(ix).sort_index()

        a, b = part("fixed"), part("matched31")
        for col in ["ridge_hits", "quota", "eligible"]:
            pd.testing.assert_series_equal(a[col], b[col])
        for k in ("fixed", "learned"):
            for p in ("fixed", "learned"):
                entry = (a if p == "fixed" else b).new_hits
                keep = a if k == "fixed" else b
                h = keep.hits - keep.new_hits + entry
                out = pd.DataFrame(
                    dict(
                        batch=stage,
                        retention=k,
                        admission=p,
                        quota=a.quota,
                        hits=h,
                        shortfall=(a.ridge_hits - h).clip(lower=0),
                        added=h - a.hits,
                        below=(a.ridge_hits > h).astype(int),
                    )
                )
                assert (abs(a.ridge_hits - h) <= a.quota).all()
                frames.append(out.reset_index())
    return pd.concat(frames, ignore_index=True)


def recompute():
    df = historical_rows()
    keys = ["batch", "block", "retention", "admission"]
    tab = (
        df.groupby(keys)[["quota", "hits", "shortfall", "added", "below"]]
        .mean()
        .reset_index()
    )
    assert len(tab) == 4 * 39 and len(df) == 4 * 1040
    assert set(
        df.groupby(
            ["batch", "block", "project", "direction", "retention", "admission"]
        ).size()
    ) == {20}
    m = (
        tab.groupby(["batch", "retention", "admission"])[
            ["quota", "hits", "shortfall", "added", "below"]
        ]
        .mean()
        .reset_index()
    )
    return {"blocks": tab, "batches": m}


if __name__ == "__main__":
    tables = recompute()
    for key, frame in tables.items():
        p = OUT / ("posthoc_" + key + ".csv")
        if "--verify" in sys.argv:
            pd.testing.assert_frame_equal(frame, pd.read_csv(p), atol=1e-10, rtol=1e-10)
        else:
            frame.to_csv(p, index=False, float_format="%.14g")
    print(tables["batches"].round(5).to_string(index=False))
