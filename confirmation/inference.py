"""Project-weighted inference with a single frozen two-comparison family."""

from itertools import product
from locked import save, np, pd, verify_lock, OUT, PROJECTS
from scipy.stats import binomtest, t


def holm(p):
    p = np.asarray(p)
    j = np.argsort(p, kind="stable")
    out = np.zeros(len(p))
    out[j] = np.minimum(1.0, np.maximum.accumulate(p[j] * np.arange(len(p), 0, -1)))
    return out


def paired(x):
    x = np.array(x, float)
    n = len(x)
    delta = x.mean()
    margin = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    signs = np.asarray(list(product([-1, 1], repeat=n)))
    extreme = np.abs(signs @ x) >= abs(x.sum()) - 1e-10
    wins = int((x > 1e-10).sum())
    losses = int((x < -1e-10).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    loo = (x.sum() - x) / (n - 1)
    return dict(
        n=n,
        delta=delta,
        lower=delta - margin,
        upper=delta + margin,
        median=np.median(x),
        minimum=min(x),
        maximum=max(x),
        positive=wins,
        negative=losses,
        tied=n - wins - losses,
        loo_low=min(loo),
        loo_high=max(loo),
        sign_p=p,
        extreme=int(extreme.sum()),
        flips=len(extreme),
        signflip=extreme.mean(),
    )


def tabulate(data):
    k = ["project", "draw"]
    for ref in ["local", "ridge"]:
        d = data.loc[data.method == ref, k + ["hits"]].rename(columns={"hits": "other"})
        data = data.merge(d, on=k, validate="many_to_one")
        data[ref + "_shortfall"] = (data.other - data.hits).clip(lower=0)
        data[ref + "_decline"] = (data.other > data.hits).astype(int)
        data = data.drop(columns="other")
    studies = data.drop(columns="draw").groupby(["project", "method"]).mean()
    return studies, studies.groupby("method").mean()


def compute(raw, rot):
    assert len(raw) == 10000 and len(rot) == 4000
    assert set(raw.project) == {r[0] for r in PROJECTS}
    assert set(raw.method) == set(
        "local local_base ridge fixed unprotected protected fallback constant adaptive adaptive_base".split()
    )
    assert (raw.groupby(["project", "method"]).draw.nunique() == 100).all()
    assert set(raw.draw) == set(range(100))
    assert raw.hits.between(0, 100).all() and (raw.strict <= raw.hits).all()
    assert raw.stability.between(0, 1).all() and raw.eligible.between(2000, 44850).all()
    assert not raw.duplicated(["project", "method", "draw"]).any()
    assert not rot.duplicated(["project", "shift", "draw"]).any()
    assert set(rot["shift"]) == set(range(20)) and set(rot.draw) == set(range(20))
    assert np.isfinite(raw.select_dtypes("number").values).all()
    assert (
        (
            raw.groupby(["project", "draw"])[
                ["stability", "eligible", "retention"]
            ].nunique()
            == 1
        )
        .all()
        .all()
    )
    first = raw[raw.draw < 20].copy()
    by, avg = tabulate(first)
    wide = by.hits.unstack()
    large, more = tabulate(raw)
    long = large.hits.unstack()
    study = wide.copy()
    pair = ["project", "draw"]
    a = first[first.method == "adaptive"].set_index(pair).hits.sort_index()
    check = rot[rot["shift"] == 0].set_index(pair).hits.sort_index()
    pd.testing.assert_series_equal(a, check, check_dtype=False)
    study["rotated"] = rot[rot["shift"] != 0].groupby("project").hits.mean()
    study["stability"] = by.stability.unstack().adaptive
    spec = [
        ("increment", "adaptive", "ridge"),
        ("weight", "adaptive", "constant"),
        ("alignment", "adaptive", "rotated"),
        ("local_features", "local", "local_base"),
        ("transfer_features", "adaptive", "adaptive_base"),
        ("guard", "protected", "unprotected"),
        ("vs_protected", "adaptive", "protected"),
        ("vs_fallback", "adaptive", "fallback"),
        ("vs_fixed", "adaptive", "fixed"),
        ("original_vs_ridge", "protected", "ridge"),
    ]
    rows = []
    loo = []
    for name, left, right in spec:
        d = study[left] - study[right]
        study[name] = d
        rec = dict(contrast=name, left=left, right=right, **paired(d))
        if name in ["increment", "weight"]:
            rec["delta_100"] = (long[left] - long[right]).mean()
            rec["delta_later80"] = (
                (long[left] - long[right]) * 100 - d * 20
            ).mean() / 80
            rec["delta_strict"] = (
                by.strict.unstack()[left] - by.strict.unstack()[right]
            ).mean()
            rec["delta_corr"] = (
                by.correlation.unstack()[left] - by.correlation.unstack()[right]
            ).mean()
            study[name + "_100"] = long[left] - long[right]
            for project in d.index:
                loo.append(
                    dict(contrast=name, excluded=project, mean=d.drop(project).mean())
                )
        else:
            for k in ["sign_p", "signflip", "extreme", "flips"]:
                rec.pop(k)
        rows.append(rec)
    test = pd.DataFrame(rows)
    test.loc[:1, "holm"] = holm(test.signflip[:2])
    return dict(
        projects=study.reset_index(),
        summary=avg.reset_index(),
        estimates=by.reset_index(),
        contrasts=test,
        influence=pd.DataFrame(loo),
        sensitivity=large.reset_index(),
        summary_100=more.reset_index(),
    )


if __name__ == "__main__":
    verify_lock()
    tabs = compute(pd.read_csv(OUT / "draws.csv"), pd.read_csv(OUT / "rotations.csv"))
    for key, df in tabs.items():
        save(df, key)
    print(tabs["contrasts"].iloc[:2].T)
