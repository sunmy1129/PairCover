"""One primary project-level test. Policy changes are descriptive."""

from itertools import product
from scipy.stats import t
from fit_calibration import ROOT, OUT, pd, np
from paircover.calibration import load
import sys

sys.path.insert(0, str(ROOT / "risk"))
from report import uniform

NAMES = [
    "ridge",
    "adaptive",
    "unprotected",
    "constant",
    "local",
    "original",
    "first_k",
    "prefix",
    "uniform",
    "pooled",
    "revised",
]


def score(p, y):
    p = np.asarray(p)
    y = np.asarray(y, float)
    u = np.clip(p, 1e-12, 1 - 1e-12)
    return dict(
        brier=np.mean((p - y) ** 2),
        observed=y.mean(),
        forecast=p.mean(),
        abs_error=abs(p.mean() - y.mean()),
        logloss=-np.mean(y * np.log(u) + (1 - y) * np.log1p(-u)),
    )


def primary(x):
    x = np.array(x, float)
    n = len(x)
    signs = np.array(list(product([-1, 1], repeat=n)))
    extreme = int((np.abs(signs @ x) >= abs(x.sum()) - 1e-13).sum())
    h = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    deletion = (x.sum() - x) / (n - 1)
    return dict(
        n=n,
        delta=x.mean(),
        lower=x.mean() - h,
        upper=x.mean() + h,
        omit_min=deletion.min(),
        omit_max=deletion.max(),
        higher=int(sum(x > 0)),
        lower_count=int(sum(x < 0)),
        extreme=extreme,
        total=2**n,
        p=extreme / 2**n,
    )


def compute(d, e, registry):
    fit = load()
    rate = np.mean([f["rate"][0] for f in fit["selected"]])
    stats = []
    policies = []
    checks = []
    bins = []
    for name, g in d.groupby("project", sort=False):
        v = e[e.project == name].copy()
        if len(v):
            for a in ["raw", "selected", "pooled", "constant_rate"]:
                pred = (
                    v[a + "_loss"].to_numpy()
                    if a != "constant_rate"
                    else np.repeat(rate, len(v))
                )
                actual = v.change.values < 0
                stats.append(
                    dict(
                        project=name,
                        endpoint="exchange",
                        model=a,
                        n=len(v),
                        **score(pred, actual),
                    )
                )
                for low, high in zip(
                    [0, 0.05, 0.1, 0.2, 0.4], [0.05, 0.1, 0.2, 0.4, 1.00001]
                ):
                    mask = (pred >= low) & (pred < high)
                    if mask.any():
                        bins.append(
                            dict(
                                project=name,
                                model=a,
                                low=low,
                                high=min(high, 1),
                                n=int(mask.sum()),
                                forecast=pred[mask].mean(),
                                observed=actual[mask].mean(),
                            )
                        )
        for model, z in [("raw", g.raw_panel), ("selected", g.new_panel)]:
            stats.append(
                dict(
                    project=name,
                    endpoint="panel",
                    model=model,
                    n=len(g),
                    **score(z, g.adaptive < g.ridge),
                )
            )
        for model in NAMES:
            difference = g[model] - g.ridge
            harm = np.maximum(0, -difference).mean()
            freq = (difference < 0).mean()
            if model == "uniform":
                vals = [
                    uniform(
                        int(r.changes), int(r.retained), int(r.benefit), int(r.harm)
                    )
                    for r in g.itertuples()
                ]
                harm, freq = np.mean(vals, axis=0)
            policies.append(
                dict(
                    project=name,
                    model=model,
                    hits=g[model].mean(),
                    strict=g[model + "_strict"].mean(),
                    delta=difference.mean(),
                    shortfall=harm,
                    decline=freq,
                )
            )
        chosen = v[v.retained == 1]
        checks.append(
            dict(
                project=name,
                offers=g.offers.mean(),
                retained=g.retained.mean(),
                raw=v.raw_loss.sum() / len(g),
                recalibrated=v.selected_loss.sum() / len(g),
                observed=(v.change < 0).sum() / len(g),
                policy_prediction=chosen.selected_loss.sum() / len(g),
                policy_observed=(chosen.change < 0).sum() / len(g),
                policy_over_one=(
                    chosen[chosen.change < 0].groupby("draw").size() > 1
                ).sum()
                / len(g),
            )
        )
    stats = pd.DataFrame(stats)
    policies = pd.DataFrame(policies)
    checks = pd.DataFrame(checks)
    z = stats[stats.endpoint == "exchange"].pivot(
        index="project", columns="model", values="brier"
    )
    z["difference"] = z.raw - z.selected
    compar = pd.DataFrame([primary(z.difference)])
    groups = {
        "all": registry.project,
        "RNA": registry.loc[registry.target_type == "RNA", "project"],
        "arrays": registry.loc[registry.target_type != "RNA", "project"],
        "cancer": registry.loc[registry.project != "Psoriasis", "project"],
    }

    def agg(a, idx):
        ret = []
        for group, projects in groups.items():
            b = (
                a[a.project.isin(projects)]
                .groupby(idx, as_index=False)
                .mean(numeric_only=True)
                if idx
                else a[a.project.isin(projects)].mean(numeric_only=True).to_frame().T
            )
            ret.append(b.assign(group=group))
        return pd.concat(ret, ignore_index=True)

    return dict(
        scores=stats,
        policy=policies,
        calibration=agg(stats, ["endpoint", "model"]),
        retrieval=agg(policies, ["model"]),
        risk=checks,
        counts=agg(checks, []),
        bins=pd.DataFrame(bins),
        primary=compar,
        differences=z.reset_index(),
    )


def inputs(path=OUT):
    return [
        pd.read_csv(path / (x + ".csv"), float_precision="round_trip")
        for x in ["draws", "exchanges", "studies"]
    ]


if __name__ == "__main__":
    tables = compute(*inputs())
    for name, data in tables.items():
        data.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    for key in ["primary", "differences", "calibration", "retrieval", "counts"]:
        d = tables[key]
        print((d[d.group == "all"] if "group" in d else d).to_string(index=False))
