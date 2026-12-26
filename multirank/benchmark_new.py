"""Audit scores on a common proposal set and compare top-100 nominations."""

from extract_edges import *
from paircover import conditional, risk
from scipy.stats import rankdata, t
from itertools import product
import json


def nominate(F, inc, entr, Z, p, fit, legacy):
    """Return only positions, forecast probabilities and unchanged controls."""
    c = F[:, model.BASE.index("constant")]
    v = model.predict(F, inc, entr, Z, p, fit)
    reduced = 0.25 * v["pooled"] + 0.75 * conditional.predict(Z, p, fit["simplified"])
    oldbase, oldjoint = conditional.forecast(Z, p, legacy)
    q = v["probability"]
    small = np.mean(model.heads(F, fit["ranking"]), axis=0)
    risks = dict(
        pooled=v["pooled"][:, 0],
        simplified=reduced[:, 0],
        joint=v["joint"][:, 0],
        legacy=oldjoint[:, 0],
        marginal=q[inc] * (1 - q[entr]),
        scores=model.diagnose(small, inc, entr, v["joint"]),
        multirank=v["loss"],
    )

    def top(x):
        return np.argsort(-x, kind="stable")[:100]

    methods = {k: top(F[:, j]) for j, k in enumerate(model.BASE)}
    ridge = methods["ridge"]

    def swap(pick):
        return np.r_[ridge[~np.isin(ridge, inc[pick])], entr[pick]]

    assert set(swap(np.arange(len(inc)))) == set(methods["adaptive"])
    methods.update(
        guarded=swap(conditional.guarded(oldbase, oldjoint)[0]),
        unrestricted=swap(risk.select(oldjoint)),
        joint=swap(risk.select(v["joint"])),
        simplified=swap(risk.select(reduced)),
        pooled=swap(risk.select(v["pooled"])),
        absolute=top(model.order(v["absolute"], c)),
        relative=top(model.order(v["relative"], c)),
        scores=top(model.order(small, c)),
        no_anchor=top(q),
        multirank=top(v["score"]),
    )

    # Rank the same pool subject only to a matched number of changes.
    def budget(score, k):
        order = np.argsort(-score, kind="stable")
        same = np.isin(order, ridge)
        return np.r_[order[same][: 100 - k], order[~same][:k]]

    k = len(set(methods["constant"]) - set(ridge))
    methods["same_count"] = budget(v["score"], k)
    methods["fixed_ten"] = budget(c, 10)
    methods["learned_ten"] = budget(v["score"], 10)
    methods["consensus"] = top(
        np.mean(np.column_stack([model.standard(F[:, k]) for k in range(4)]), axis=1)
    )
    # Top 100 restricted to ridge/adaptive union.
    allowed = np.union1d(ridge, methods["adaptive"])
    methods["narrow"] = allowed[top(v["score"][allowed])]
    return methods, risks, q


def evaluate_pool(data, fit, legacy):
    names, F, tag, count, indices, Z, p, ranks = data
    d, e = [], []
    for i, (project, draw) in enumerate(names):
        ix = slice(*tag[i])
        m = slice(*indices[i])
        x = F[ix]
        inc, entr = x[:, 0].astype(int), x[:, 1].astype(int)
        inc = np.flatnonzero(inc >= 0)[np.argsort(inc[inc >= 0])]
        entr = np.flatnonzero(entr >= 0)[np.argsort(entr[entr >= 0])]
        methods, pred, q = nominate(x[:, 2:], inc, entr, Z[m], p[m], fit, legacy)
        y = ranks[ix] <= count[i] // 20
        strict = ranks[ix] <= count[i] // 100
        row = dict(project=project, draw=int(draw))
        for k, idx in methods.items():
            assert len(idx) == len(set(idx)) == 100
            new = idx[~np.isin(idx, methods["ridge"])]
            old = methods["ridge"][~np.isin(methods["ridge"], idx)]
            d.append(
                dict(
                    **row,
                    model=k,
                    hits=int(y[idx].sum()),
                    strict=int(strict[idx].sum()),
                    changes=len(new),
                    added=int(y[new].sum()),
                    displaced=int(y[old].sum()),
                    eligible=int(count[i]),
                    pool=len(y),
                    edge_brier=np.mean((q - y) ** 2),
                )
            )
        e.append(
            pd.DataFrame(
                dict(
                    **row,
                    position=np.arange(len(inc)),
                    harm=(y[inc] & ~y[entr]).astype(int),
                    **pred,
                )
            )
        )
    return pd.DataFrame(d), pd.concat(e, ignore_index=True)


def combine(test=True):
    designs = []
    names = []
    ranks = []
    block = []
    Z = []
    raw = []
    tags = []
    count = []
    a = b = 0
    for name, _, _ in tasks(test):
        d = pd.read_pickle(WORK / "panels" / (name + ".pkl"))
        joint = pd.read_pickle(WORK / "panels" / (name + ".joint.pkl"))
        for draw, part in d.groupby("draw", sort=True):
            f, p = joint[draw]
            names.append((name, str(draw)))
            designs.append(part[["before", "after", *model.NAMES]].to_numpy())
            ranks.extend(part["rank"])
            count.append(part.eligible.iat[0])
            Z.append(f)
            raw.append(p)
            tags.append([a, a + len(part)])
            a += len(part)
            block.append([b, b + len(f)])
            b += len(f)
    return [
        np.asarray(names),
        np.vstack(designs),
        np.asarray(tags),
        np.asarray(count),
        np.asarray(block),
        np.vstack(Z),
        np.vstack(raw),
        np.asarray(ranks),
    ]


def audit(data):
    return evaluate_pool(data, model.load(), conditional.load())


def stats(delta):
    delta = np.array(delta, float)
    n = len(delta)
    half = t.ppf(0.975, n - 1) * delta.std(ddof=1) / np.sqrt(n)
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    flips = signs @ delta
    eps = 1.0e-11
    right = np.count_nonzero(flips >= delta.sum() - eps)
    return dict(
        n=n,
        mean=delta.mean(),
        lower=delta.mean() - half,
        upper=delta.mean() + half,
        positive=(delta > eps).sum(),
        negative=(delta < -eps).sum(),
        right_count=right,
        total=2**n,
        one_sided=right / 2**n,
        two_sided=np.mean(abs(flips) >= abs(delta.sum()) - eps),
        omit_min=(delta.sum() - delta.max()) / (n - 1),
        omit_max=(delta.sum() - delta.min()) / (n - 1),
    )


def summarize(d, e):
    assert (
        d.hits - d.added + d.displaced
        == d.groupby(["project", "draw"]).hits.transform("first")
    ).all()
    d = d.copy()
    d["shortfall"] = np.maximum(d.displaced - d.added, 0)
    d["below"] = (d.shortfall > 0).astype(float)
    perf = (
        d.groupby(["project", "model"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="draw")
    )
    means = perf.groupby("model", as_index=False).mean(numeric_only=True)
    rows = []
    for name, r in e.groupby("project"):
        y = r.harm.to_numpy()
        for k in e.columns[4:]:
            q = r[k].to_numpy()
            assert np.isfinite(q).all() and min(q) >= 0 and max(q) <= 1
            a = y.sum()
            b = len(y) - a
            u = (
                np.nan
                if a * b == 0
                else (rankdata(q)[y == 1].sum() - a * (a + 1) / 2) / (a * b)
            )
            q0 = np.clip(q, 1e-12, 1 - 1e-12)
            rows.append(
                dict(
                    project=name,
                    model=k,
                    n=len(y),
                    events=a,
                    brier=np.mean((q - y) ** 2),
                    log_loss=-np.mean(y * np.log(q0) + (1 - y) * np.log1p(-q0)),
                    observed=y.mean(),
                    forecast=q.mean(),
                    mae=abs(q.mean() - y.mean()),
                    auc=u,
                )
            )
    r = pd.DataFrame(rows)
    avg = r.groupby("model", as_index=False).mean(numeric_only=True)
    h = perf.pivot(index="project", columns="model", values="hits")
    b = r.pivot(index="project", columns="model", values="brier")
    eff = pd.DataFrame(
        dict(
            simple=b.simplified - b.multirank,
            pooled=b.pooled - b.multirank,
            constant=h.multirank - h.constant,
            unrestricted=h.multirank - h.unrestricted,
            ridge=h.multirank - h.ridge,
            joint=b.joint - b.multirank,
            matched=h.same_count - h.constant,
            guarded=h.multirank - h.guarded,
            adaptive=h.multirank - h.adaptive,
            scores=b.scores - b.multirank,
        )
    )
    tests = pd.DataFrame(
        [
            dict(
                endpoint=k,
                required=k in ["simple", "pooled", "constant", "unrestricted", "ridge"],
                **stats(eff[k].dropna()),
            )
            for k in eff
        ]
    )
    return dict(
        means=means,
        performance=perf,
        forecasts=avg,
        project_risk=r,
        effects=eff.reset_index(),
        tests=tests,
    )


def run():
    data = combine()
    np.savez_compressed(OUT / "audit.npz", *data)
    d, e = audit(data)
    results = summarize(d, e)
    for k, x in results.items():
        x.to_csv(OUT / (k + ".csv"), index=False, float_format="%.14g")
    for k, x in [("panels", d), ("proposals", e)]:
        x.to_csv(
            OUT / (k + ".csv.gz"),
            index=False,
            float_format="%.15g",
            compression=dict(method="gzip", mtime=0),
        )
    print(results["tests"].to_string(index=False))


if __name__ == "__main__":
    run()
