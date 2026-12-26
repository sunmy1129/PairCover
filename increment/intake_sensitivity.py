"""Repeat all three affected comparisons with the initial inclusion rules."""

from external8 import *
from screen8 import maps_for_inputs, screen, PAIRS

AFFECTED = {"Lung", "Thyroid", "MuscleB"}


def run():
    if "--verify" in sys.argv:
        subset = pd.read_csv(OUT / "initial_draws.csv.gz")
    else:
        maps = maps_for_inputs()
        for t in PAIRS:
            if t[0] in AFFECTED and t[0] in studies():
                screen(t, maps, (set(), set(), set()), initial=True)
        tasks = [(b, "initial_" + p, d, s) for b, p, d, s in tasks8() if p in AFFECTED]
        with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "5"))) as workers:
            inputs = [v for rows in workers.map(design, tasks) for v in rows]
        out = []
        for b, p, d, seed, j, n, pool, raw, E, ranks in inputs:
            F = np.zeros((len(raw), len(m.NAMES)))
            F[:, [m.NAMES.index(k) for k in COLUMNS]] = raw
            ctx = dict(block=b, project=p[len("initial_") :], direction=d, draw=j)
            details, _, _ = measure(ctx, ranks, n, *predict(F, E, seed * 20 + j), None)
            out.extend(details)
        subset = pd.DataFrame(out)
        subset.to_csv(
            OUT / "initial_draws.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
            float_format="%.14g",
        )
    d = pd.read_csv(OUT / "external_panels.csv.gz").query("budget=='natural'")
    d = d[~d.project.isin(AFFECTED)]
    combined = grouped(pd.concat([d, subset], ignore_index=True))
    for k in ("effects", "means"):
        path = OUT / ("initial_" + k + ".csv")
        if "--verify" not in sys.argv:
            combined[k].to_csv(path, index=False, float_format="%.14g")
        pd.testing.assert_frame_equal(
            combined[k], pd.read_csv(path), atol=1e-10, rtol=1e-10
        )
    print(combined["effects"].iloc[:, 1:3].mean())


if __name__ == "__main__":
    run()
