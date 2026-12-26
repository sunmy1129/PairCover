"""Audit archived historical predictions and reproduce model development diagnostics."""

from learn import *
from fit_calibration import old
from paircover.calibration import transform


def check():
    d, e = old()
    recent = pd.read_csv(ROOT / "calibrated/results/exchanges.csv")
    x = pd.read_csv(OUT / "dev_exchanges.csv.gz")
    b = pd.read_csv(OUT / "dev_panels.csv.gz")
    assert (
        len(b) == 420
        and len(x) == 5420
        and not x.duplicated(["project", "draw", "position"]).any()
    )
    assert not set(x.project) & set(risk.load()["projects"])
    for group, raw in [
        ("earlier", e.rename(columns=dict(swap="position"))),
        ("recent", recent),
    ]:
        y = x[x.project.isin(raw.project)]
        if group == "recent":
            y = y[y.original == 1]
            raw = raw.rename(columns={"raw_" + k: k for k in ["loss", "tie", "gain"]})
        z = y.merge(raw, on=["project", "draw", "position"], validate="one_to_one")
        assert len(z) == len(y) == len(raw) and ((z.after - z.before) == z.change).all()
        if group == "earlier":
            assert (z.chosen == z.original).all()
        for k in ["loss", "tie", "gain"]:
            np.testing.assert_allclose(z[k + "_x"], z[k + "_y"], atol=1.0e-7)
    print(
        "Verified 21 development comparisons and all previously archived risk probabilities."
    )


def diagnose():
    check()
    rows = []
    x = pd.read_csv(OUT / "dev_exchanges.csv.gz")
    b = pd.read_csv(OUT / "dev_panels.csv.gz")
    projects = sorted(x.project.unique())
    for k in range(7):
        mask = x.project.isin(projects[k::7])
        tr, te = x[~mask], x[mask].reset_index(drop=True)
        p = split(te)[1]
        base = transform(p, [fit_one(split(tr)[1], outcome(tr) + 1, tr.project)])
        pars = [getfit(tr, name, 0.03) for name in ["relative", "full"]]
        core = np.mean([model.predict(*split(te), m) for m in pars], axis=0)
        q = 0.25 * base + 0.75 * core
        for project, part in te.groupby("project"):
            loss = part.before > part.after
            for name, pred in [("pooled", base), ("joint", q), ("unguarded", q)]:
                changes = []
                for draw in range(20):
                    ix = part.index[part.draw == draw]
                    pick = (
                        model.guarded(base[ix], q[ix])[0]
                        if name == "joint"
                        else risk.select(pred[ix])
                    )
                    changes.append(outcome(te)[ix][pick].sum())
                rows.append(
                    dict(
                        project=project,
                        fold=k,
                        model=name,
                        brier=np.mean((pred[part.index, 0] - loss) ** 2),
                        gain=np.mean(changes),
                        shortfall=np.maximum(0, -np.array(changes)).mean(),
                    )
                )
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "development.csv", index=False, float_format="%.12g")
    print(f.groupby("model").mean(numeric_only=True))


if __name__ == "__main__":
    diagnose()
