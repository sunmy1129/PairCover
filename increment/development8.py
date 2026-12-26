from fit8 import *
from experiment import *


def calculate():
    d = augmented()
    prob = {k: oof(d, k).mean(axis=1) for k in VIEWS}
    rows = []
    for (name, j), ix in d.groupby(["project", "draw"], sort=False).indices.items():
        frame = d.iloc[ix]
        ctx = dict(block=name, project=name, direction="forward", draw=j)
        r = frame.ridge.to_numpy()
        c = frame.constant.to_numpy()
        q = {k: p[ix] for k, p in prob.items()}
        for k in BUDGETS:
            batch, _, _ = measure(
                ctx, frame["rank"].values, int(frame.eligible.iloc[0]), r, c, q, None, k
            )
            rows.extend(batch)
    summary = grouped(pd.DataFrame(rows))
    return dict(
        means=summary["means"],
        studies=summary["studies"],
        effects=summary["effects"],
        summary=tests(summary["effects"], False),
    )


if __name__ == "__main__":
    results = calculate()
    print(results["means"].query("budget=='natural'").round(5).to_string(index=False))
    print(results["summary"].round(5).to_string(index=False))
    if "--write" in sys.argv:
        write_tables("development_", results)
    for name, tab in results.items():
        pd.testing.assert_frame_equal(
            tab,
            pd.read_csv(OUT / ("development_" + name + ".csv")),
            rtol=1e-10,
            atol=1e-10,
        )
