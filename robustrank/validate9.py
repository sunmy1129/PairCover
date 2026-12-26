"""Cross-validation summaries. Retain the same ridge pairs in a factorial contrast."""

from fit9 import *


def report():
    d = dataset()
    preds = {k: oof(d, k).mean(1) for k in SPECS}
    rows = []
    for (_, _), view in d.groupby(["project", "draw"], sort=False):
        idx = view.index
        r, c = view.ridge.values, view.constant.values
        top = np.argsort(-r, kind="stable")[:100]
        old = np.isin(np.arange(len(r)), top)
        anchor = np.argsort(-c, kind="stable")[:100]
        k = int((~old[anchor]).sum())
        y = view.label.to_numpy()
        strict = (view["rank"] <= view.eligible // 100).values
        base = int(y[top].sum())
        scores = {key: p[idx] for key, p in preds.items()}
        scores.update(fixed=c, ridge_order=r)
        for name, z in scores.items():
            for blend in [0, 0.25, 0.5] if name in SPECS else [0]:
                v = m.standard(z) * (1 - blend) + m.standard(c) * blend
                take = matched.constrained_order(v, top, k)
                new = take[~old[take]]
                h = int(y[take].sum())
                h2 = int(y[new].sum() + y[anchor[old[anchor]]].sum())
                rows.append(
                    dict(
                        project=view.project.iloc[0],
                        fold=view.fold.iloc[0],
                        model=name,
                        blend=blend,
                        hits=h,
                        strict=strict[take].sum(),
                        shortfall=max(0, base - h),
                        quota=k,
                        incoming=y[new].sum(),
                        fixed_retention=h2,
                        fixed_loss=max(0, base - h2),
                        ridge=base,
                    )
                )
    s = (
        pd.DataFrame(rows)
        .groupby(["project", "fold", "model", "blend"], as_index=False)
        .mean()
    )
    t = (
        s.drop(columns=["project", "fold"])
        .groupby(["model", "blend"], as_index=False)
        .mean()
    )
    for file, tab in [("cv_studies", s), ("cv_means", t)]:
        path = OUT / (file + ".csv")
        if "--write" in sys.argv:
            tab.to_csv(path, index=False, float_format="%.14g")
        pd.testing.assert_frame_equal(tab, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    print(t.round(5).to_string(index=False))


if __name__ == "__main__":
    report()


def factorial():
    d = dataset()
    preds = {k: oof(d, k).mean(1) for k in SPECS}
    rows = []
    for (project, draw), view in d.groupby(["project", "draw"], sort=False):
        idx = view.index
        r, c = view.ridge.values, view.constant.values
        top = np.argsort(-r, kind="stable")[:100]
        old = np.isin(np.arange(len(r)), top)
        k = int((~old[np.argsort(-c, kind="stable")[:100]]).sum())
        y = view.label.to_numpy()
        base = int(y[top].sum())
        hits = {}
        for key, p in preds.items():
            s = matched.constrained_order(m.order(p[idx], c), top, k)
            hits[key] = (int(y[s[old[s]]].sum()), int(y[s[~old[s]]].sum()))
        for a, (h, _) in hits.items():
            for b, (_, u) in hits.items():
                loss = max(0, base - h - u)
                rows.append(
                    dict(
                        project=project,
                        draw=draw,
                        retain=a,
                        admit=b,
                        hits=h + u,
                        loss=loss,
                        utility=h + u - loss,
                    )
                )
    tab = (
        pd.DataFrame(rows)
        .groupby(["retain", "admit"], as_index=False)[["hits", "loss", "utility"]]
        .mean()
        .sort_values("utility", ascending=False, ignore_index=True)
    )
    path = OUT / "cv_factorial.csv"
    if "--write" in sys.argv:
        tab.to_csv(path, index=False, float_format="%.14g")
    pd.testing.assert_frame_equal(tab, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    print(tab.head(8))


if __name__ == "__main__":
    factorial()
