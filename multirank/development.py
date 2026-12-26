"""Exploratory six-fold diagnostics. Requires screen.py predictions on development."""

from fit_edges import *


def main():
    d = get()
    e = ledger().sort_values(["project", "draw", "position"]).reset_index(drop=True)
    inc = d[d.before >= 0].sort_values(["project", "draw", "before"]).index
    new = d[d.after >= 0].sort_values(["project", "draw", "after"]).index
    y = (e.before > e.after).values
    assert np.array_equal(e.before, d.loc[inc, "label"]) and np.array_equal(
        e.after, d.loc[new, "label"]
    )
    base = baselines(e)
    edges = d.groupby("group").indices.values()

    def hit(q):
        at = np.array([ix[np.argsort(-q[ix], kind="stable")[:100]] for ix in edges])
        return d.label.values[at].sum(1).reshape(-1, 20).mean(1)

    def brier(p):
        return pd.Series((p - y) ** 2).groupby(e.project).mean()

    def standard(x):
        a = pd.Series(x)
        g = a.groupby(d.group)
        return ((a - g.transform("mean")) / g.transform("std").clip(lower=0.01)).values

    def load(k):
        return np.load(WORK / (k + ".npy"))

    q = (load("support_learn") + load("support_trees")) / 2
    a = pd.DataFrame(index=d.project.unique())
    a["ridge"] = hit(d.ridge.values)
    a["fixed"] = hit(d.constant.values)
    for alpha in (0, 0.25, 0.5, 0.75):
        a["hits_" + str(alpha)] = hit(
            (1 - alpha) * standard(q) + alpha * standard(d.constant.values)
        )
    for k, p in base.items():
        a["brier_" + k] = brier(p)
    for alpha in (0, 0.25, 0.5):
        a["brier_" + str(alpha)] = brier(
            (1 - alpha) * q[inc] * (1 - q[new]) + alpha * base["joint"]
        )
    a.to_csv(OUT / "development.csv", index_label="project")
    print(a.mean().to_string())


if __name__ == "__main__":
    main()
