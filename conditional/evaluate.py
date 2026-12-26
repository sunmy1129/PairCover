"""Run the prespecified contrasts on the same paired proposals in every arm."""

import json, sys
from itertools import product
from scipy.stats import rankdata, t
from learn import split, ablate, outcome
from collect import HERE, WORK, ROOT, OUT, model, risk, np, pd
from paircover import calibration


def contrasts(value):
    x = np.asarray(value, float)
    n = len(x)
    if not 2 <= n <= 16:
        raise ValueError("Expected 2 to 16 independent projects")
    signs = np.array(list(product([-1, 1], repeat=n)))
    scores = signs @ x
    high = (scores >= x.sum() - 1e-12).sum()
    extreme = (abs(scores) >= abs(x.sum()) - 1e-12).sum()
    d = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    omit = (x.sum() - x) / (n - 1)
    return dict(
        n=n,
        mean=x.mean(),
        lower=x.mean() - d,
        upper=x.mean() + d,
        positive=(x > 1.0e-12).sum(),
        negative=(x < -1.0e-12).sum(),
        omit_min=omit.min(),
        omit_max=omit.max(),
        right_count=high,
        extreme=extreme,
        total=len(signs),
        one_sided=high / len(signs),
        two_sided=extreme / len(signs),
    )


def assess(x, panels):
    x = x.reset_index(drop=True)
    F, P = split(x)
    base, q = model.forecast(F, P, model.load())
    extra = ablate(F, P, base, json.loads((HERE / "controls.json").read_text()))
    original = calibration.load()
    prob = dict(
        pooled=base,
        joint=q,
        raw=P,
        old_pooled=calibration.transform(P, original["pooled"]),
        **extra,
    )
    audit = x[
        [
            "project",
            "draw",
            "position",
            "original",
            "before",
            "after",
            "before_strict",
            "after_strict",
        ]
    ].copy()
    for name, p in prob.items():
        for j, label in enumerate(["loss", "tie", "gain"]):
            audit[name + "_" + label] = p[:, j]
    choices = []
    for row in panels.to_dict("records"):
        mask = (x.project == row["project"]) & (x.draw == row["draw"])
        ix = x.index[mask]
        p = base[ix]
        u = q[ix]
        chosen, weight, blended = model.guarded(p, u)
        old = np.flatnonzero(x.original.values[ix])
        pick = dict(
            pooled=risk.select(p),
            joint=chosen,
            unrestricted=risk.select(u),
            direct=model.guarded(p, extra["direct"][ix])[0],
            scores=model.guarded(p, extra["scores"][ix])[0],
            raw=old,
            rc4=old[
                risk.select(calibration.transform(P[ix][old], original["selected"]))
            ],
            first=np.arange(len(chosen)),
        )
        net = p[:, 2] - p[:, 0]
        pick["matched"] = np.argsort(-net, kind="stable")[: len(chosen)]
        row["fraction"] = weight
        row["changed"] = int(set(chosen) != set(pick["pooled"]))
        row["guard_used"] = int(weight < 1.0)
        row["value_floor"] = 0.90 * net[pick["pooled"]].sum()
        row["value"] = net[chosen].sum()
        row["budget_charge"] = np.ceil(blended[chosen, 0] * 100).sum()
        for name, ids in pick.items():
            audit.loc[ix, "use_" + name] = np.isin(np.arange(len(ix)), ids).astype(int)
            row[name + "_n"] = len(ids)
            for suffix in ["", "_strict"]:
                y = x["after" + suffix].values[ix] - x["before" + suffix].values[ix]
                row[name + suffix] = row["ridge" + suffix] + int(y[ids].sum())
                if name == "joint":
                    row["uniform" + suffix] = row["ridge" + suffix] + (
                        len(ids) * y.mean() if len(y) else 0
                    )
                    if not suffix:
                        row["joint_harm"] = int((y[ids] < 0).sum())
                        row["joint_gain"] = int((y[ids] > 0).sum())
                        row["joint_predicted"] = u[ids, 0].sum()
                        row["decision_predicted"] = blended[ids, 0].sum()
        choices.append(row)
    return (
        audit,
        pd.DataFrame(choices),
        list(prob),
        list(pick) + ["uniform", *risk.BASE],
    )


def summaries(audit, choices, forecasts, policies):
    stats = []
    retrieval = []
    bins = []
    for project, block in audit.groupby("project"):
        for which, part in [("all", block), ("accepted", block[block.original == 1])]:
            if part.empty:
                continue
            y = (part.before > part.after).values
            for name in forecasts:
                p = part[name + "_loss"].values
                pe = np.clip(p, 1e-12, 1 - 1e-12)
                count = y.sum()
                auc = (
                    (rankdata(p)[y].sum() - count * (count + 1) / 2)
                    / (count * (len(y) - count))
                    if 0 < count < len(y)
                    else np.nan
                )
                stats.append(
                    dict(
                        project=project,
                        subset=which,
                        model=name,
                        n=len(y),
                        events=count,
                        brier=np.mean((p - y) ** 2),
                        log_loss=-np.mean(np.where(y, np.log(pe), np.log1p(-pe))),
                        forecast=p.mean(),
                        observed=y.mean(),
                        mae=abs(p.mean() - y.mean()),
                        auc=auc,
                    )
                )
                if which == "all":
                    for low, high in zip(
                        [0, 0.05, 0.10, 0.15, 0.2, 0.3],
                        [0.05, 0.10, 0.15, 0.2, 0.3, 1.00001],
                    ):
                        use = (p >= low) & (p < high)
                        if use.any():
                            bins.append(
                                dict(
                                    project=project,
                                    model=name,
                                    lower=low,
                                    n=use.sum(),
                                    forecast=p[use].mean(),
                                    observed=y[use].mean(),
                                )
                            )
    for project, b in choices.groupby("project"):
        for name in policies:
            delta = b[name] - b.ridge
            retrieval.append(
                dict(
                    project=project,
                    model=name,
                    hits=b[name].mean(),
                    strict=b[name + "_strict"].mean(),
                    excess=delta.mean(),
                    shortfall=np.maximum(-delta, 0).mean(),
                    below=(delta < 0).mean(),
                    n=len(b),
                )
            )
    stats = pd.DataFrame(stats)
    retrieval = pd.DataFrame(retrieval)
    summary = stats[stats.subset == "all"].pivot(
        index="project", columns="model", values="brier"
    )
    hit = retrieval.pivot(index="project", columns="model", values="hits")
    assert set(summary.index) <= set(hit.index)
    effects = pd.DataFrame(
        dict(
            brier=summary.pooled - summary.joint,
            versus_ridge=hit.joint - hit.ridge,
            versus_pool=hit.joint - hit.pooled,
            margin=hit.joint - hit.pooled + 0.1,
        )
    )
    return dict(
        risk=stats,
        performance=retrieval,
        bins=pd.DataFrame(bins),
        effects=effects.reset_index(),
        means=retrieval.groupby("model", as_index=False).mean(numeric_only=True),
        forecasts=stats.groupby(["subset", "model"], as_index=False).mean(
            numeric_only=True
        ),
        tests=pd.DataFrame(
            [dict(endpoint=k, **contrasts(col.dropna())) for k, col in effects.items()]
        ),
    )


def main():
    test = "--development" not in sys.argv
    tag = "test" if test else "dev"
    folder = OUT if test else WORK / "diagnostics"
    folder.mkdir(exist_ok=True, parents=True)
    x, b = [
        pd.read_csv(OUT / (tag + "_" + k + ".csv.gz")) for k in ["exchanges", "panels"]
    ]
    if not test:
        demo = sorted(x.project.unique())[:10]
        x = x[x.project.isin(demo)]
        b = b[b.project.isin(demo)]
    if test:
        assert set(x.project).isdisjoint(model.load()["training"])
    a, c, r, h = assess(x, b)
    tables = summaries(a, c, r, h)
    for name, value in dict(audit=a, decisions=c, **tables).items():
        value.to_csv(folder / (name + ".csv"), index=False, float_format="%.14g")
    print(tables["tests"].round(6).to_string(index=False))
    print(tables["means"].round(6).to_string(index=False))
    print(tables["forecasts"].query('subset=="all"').round(6).to_string(index=False))


if __name__ == "__main__":
    main()
