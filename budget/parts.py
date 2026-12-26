"""Post hoc two-by-two study of which stratum contributed to observed shortfall."""

from validate import *
from paircover.budget_parts import components


def calculate():
    rows = []
    fit = budget.load()
    baseline = (
        pd.read_csv(OUT / "panels.csv.gz")
        .query("model in ['proposed','fixed']")
        .set_index(["project", "draw", "budget", "model"])
    )
    for project, j, n, F, pool, ranks in inputs():
        a, b = m.heads(F, fit)
        r, c = [F[:, m.NAMES.index(k)] for k in ("ridge", "constant")]
        y = ranks <= n // 20
        for k in BUDGETS:
            tag = "natural" if k is None else str(k)
            d = budget.scores(r, c, a, b, k)
            h0 = int(y[d["ridge"]].sum())
            emp = {}
            for name, idx in components(d).items():
                h = int(y[idx].sum())
                sf = max(h0 - h, 0)
                emp[name] = h
                if name in ["fixed", "proposed"]:
                    target = baseline.loc[(project, j, tag, name)]
                    assert (
                        h == target.hits
                        and sf == target.shortfall
                        and d["k"] == target.changes
                    )
                rows.append(
                    [
                        project,
                        j,
                        tag,
                        name,
                        d["k"],
                        h,
                        sf,
                        int(sf > 0),
                        int((ranks[idx] <= n // 100).sum()),
                    ]
                )
            assert (
                emp["fixed"] + emp["proposed"]
                == emp["retain_only"] + emp["recruit_only"]
            )
    d = pd.DataFrame(
        rows,
        columns="project draw budget model changes hits shortfall below strict".split(),
    )
    study = (
        d.drop(columns="draw")
        .groupby(["project", "budget", "model"], as_index=False)
        .mean()
    )
    means = study.groupby(["budget", "model"], as_index=False).mean(numeric_only=True)
    return dict(exploratory_studies=study, exploratory_means=means)


if __name__ == "__main__":
    tables = calculate()
    for name, tab in tables.items():
        path = OUT / (name + ".csv")
        if "--write" in sys.argv:
            tab.to_csv(path, index=False, float_format="%.14g")
        pd.testing.assert_frame_equal(tab, pd.read_csv(path), atol=1e-10, rtol=1e-10)
    print(tables["exploratory_means"].round(4).to_string(index=False))
