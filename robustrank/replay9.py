"""Outcome-blind selections followed by paired contrasts at the study-block level."""

from common9 import *
from paircover import context_rank as model, recruit
from experiment import stat
from concurrent.futures import ProcessPoolExecutor
from external9 import tasks, DRAWS
from scipy.stats import t

BUDGETS = {"natural": None, "k5": 5, "k10": 10, "k20": 20}
PRIMARY = [("gene", "hits"), ("average", "hits"), ("mean", "hits"), ("gene", "loss")]
SPECS = ("core", "gene", "average", "mean", "full")
COARSE = {
    "CA1": "brain",
    "Cortex": "brain",
    "Glial": "brain",
    "Lung": "thoracic",
    "Adenocarcinoma": "thoracic",
    "Melanoma": "pigment",
    "Uveal": "pigment",
}


def batches():
    with np.load(OUT / "new.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    assert list(
        zip(*[a[k] for k in ["block", "site", "direction", "seed", "shift", "draw"]])
    ) == [(*t, j) for t in tasks() for j in range(DRAWS)]
    assert a["offsets"][-1] == len(a["pool"]) == len(a["features"]) == len(a["rank"])
    for i, (lo, hi) in enumerate(zip(a["offsets"], a["offsets"][1:])):
        ix = slice(lo, hi)
        row = {
            k: a[k][i]
            for k in ["site", "block", "direction", "draw", "shift", "eligible"]
        }
        yield row, a["pool"][ix], a["features"][ix], a["fixed"][ix], a["chosen"][i], a[
            "rank"
        ][ix], a["spearman"][ix], a["concordant"][ix]


@lru_cache(maxsize=1)
def prior():
    return m.load()["support"]


def methods(X, c):
    r = X[:, 0]
    p = {k: model.predict(X, k) for k in SPECS}
    F = np.zeros((len(c), len(m.NAMES)))
    F[:, [m.NAMES.index(k) for k in m.SUPPORT]] = X[:, :25]
    F[:, m.NAMES.index("constant")] = c
    legacy = np.mean(m.heads(F, prior()), axis=0)
    a, b = [
        adm.estimates(F, X[:, 25:45], adm.load()[k]) for k in ("original", "extended")
    ]
    for label, k in BUDGETS.items():
        z = model.decide(r, c, p["full"], p["mean"], k)
        top, k, old = z["ridge"], z["k"], z["old"]

        def order(v):
            return matched.constrained_order(v, top, k)

        def cross(i, j):
            return order(np.where(old, m.order(p[i], c), m.order(p[j], c)))

        rc = recruit.decide(r, c, legacy, k)
        variants = dict(
            split=z["idx"],
            reverse=cross("mean", "full"),
            fixed=order(c),
            ridge_order=order(r),
            raw_mean=order(X[:, model.NAMES.index("mean_abs")]),
            admit31=rc["idx"],
            both31=rc["both"],
            rc8=adm.decide(r, c, a, b, k)["idx"],
            average_mean=cross("average", "mean"),
            full_average=cross("full", "average"),
        )
        variants.update({name: order(m.order(v, c)) for name, v in p.items()})
        for key, inside, outside in [
            ("split", "full", "mean"),
            ("reverse", "mean", "full"),
            ("average_mean", "average", "mean"),
            ("full_average", "full", "average"),
        ]:
            s = variants[key]
            for mask, other in [(old, inside), (~old, outside)]:
                u = variants[other]
                assert set(s[mask[s]]) == set(u[mask[u]])
        yield label, k, top, old, variants


def score(batch):
    info, pool, X, c, chosen, rank, spearman, same = batch
    n = info["eligible"]
    assert n >= 2000 and (np.diff(pool.astype(int)) > 0).all()
    for a in [rank, spearman]:
        assert len(np.unique(a)) == len(a) and 1 <= a.min() <= a.max() <= n
    y = rank <= n // 20
    rows = []
    for label, k, top, old, variants in methods(X, c):
        if label == "natural":
            np.testing.assert_array_equal(pool[variants["split"]], chosen)
        base = int(y[top].sum())
        for name, ix in dict(ridge=top, **variants).items():
            assert len(np.unique(ix)) == 100 and len(ix) == 100
            take = ix[~old[ix]]
            drop = top[~np.isin(top, ix)]
            assert len(take) == len(drop) == (0 if name == "ridge" else k)
            h = int(y[ix].sum())
            gain = int(y[take].sum())
            cost = int(y[drop].sum())
            assert h == base + gain - cost
            rows.append(
                dict(
                    **info,
                    budget=label,
                    method=name,
                    k=len(take),
                    hits=h,
                    loss=max(0, base - h),
                    harm=int(h < base),
                    strict=int((rank[ix] <= n // 100).sum()),
                    spearman=int((spearman[ix] <= n // 20).sum()),
                    signed=int((same[ix] & y[ix]).sum()),
                    retained=h - gain,
                    incoming=gain,
                    removed=cost,
                )
            )
    return rows


METRICS = [
    "k",
    "hits",
    "loss",
    "harm",
    "strict",
    "spearman",
    "signed",
    "retained",
    "incoming",
    "removed",
]


def aggregate(data, group):
    return data.groupby([*group, "budget", "method"], as_index=False)[METRICS].mean()


def delta(b, budget, other, metric):
    pivot = b[b.budget == budget].pivot(index="block", columns="method", values=metric)
    return (pivot.split - pivot[other]) * (-1 if metric in ("loss", "harm") else 1)


def adjusted(values):
    q = np.asarray(values)
    ix = np.argsort(q, kind="stable")
    return np.minimum(1, np.maximum.accumulate(q[ix] * np.arange(len(ix), 0, -1)))[
        np.argsort(ix)
    ]


def tables(raw):
    sites = aggregate(raw, ["site", "block", "shift"])
    blocks = aggregate(sites, ["block"])
    summary = aggregate(blocks, [])
    tests = []
    v = np.array([delta(blocks, "natural", ref, col) for ref, col in PRIMARY])
    n = v.shape[1]
    assert n >= 3
    samples = np.random.default_rng(917253).integers(n, size=(20000, n))
    for (ref, col), x in zip(PRIMARY, v):
        r = stat(x, True)
        lo, hi = np.quantile(x[samples].mean(1), [0.025, 0.975])
        tests.append(dict(ref=ref, metric=col, **r, boot_low=lo, boot_high=hi))
    tests = pd.DataFrame(tests)
    tests["holm"] = adjusted(tests.one_sided)
    tests["holm_two"] = adjusted(tests.two_sided)
    coarse = sites.assign(block=sites.block.replace(COARSE))
    groups = {"all": blocks, "coarse": aggregate(coarse, ["block"])}
    for key, df in [
        ("cross", sites[sites["shift"]]),
        ("same", sites[~sites["shift"]]),
        ("forward", raw[raw.direction == 0]),
        ("reverse", raw[raw.direction == 1]),
    ]:
        if len(df):
            groups[key] = aggregate(df, ["block"])
    sensitivity = []
    for group, frame in groups.items():
        for budget in BUDGETS:
            for ref in sorted(set(frame.method) - {"split"}):
                for metric in [
                    "hits",
                    "loss",
                    "harm",
                    "spearman",
                    "strict",
                    "signed",
                    "incoming",
                    "retained",
                ]:
                    x = delta(frame, budget, ref, metric).values
                    sensitivity.append(
                        dict(
                            group=group,
                            budget=budget,
                            ref=ref,
                            metric=metric,
                            **(
                                stat(x) if len(x) > 1 else dict(n=len(x), mean=x.mean())
                            ),
                        )
                    )
    return dict(
        sites_mean=sites,
        blocks=blocks,
        summary=summary,
        tests=tests,
        sensitivity=pd.DataFrame(sensitivity),
        directions=aggregate(raw, ["site", "direction"]),
    )


def run():
    with ProcessPoolExecutor(JOBS) as p:
        raw = pd.DataFrame(
            [row for part in p.map(score, batches(), chunksize=8) for row in part]
        )
    t = tables(raw)
    for key, d in t.items():
        path = OUT / (key + ".csv")
        if "--write" in sys.argv:
            d.to_csv(path, index=False, float_format="%.14g")
        pd.testing.assert_frame_equal(d, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    if "--write" in sys.argv:
        raw.to_csv(
            OUT / "draws.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 1},
        )
    pd.testing.assert_frame_equal(
        raw, pd.read_csv(OUT / "draws.csv.gz"), check_dtype=False
    )
    print(t["tests"].round(6).to_string(index=False))
    print(t["summary"].query("budget=='natural'").round(5).to_string(index=False))


if __name__ == "__main__":
    run()
