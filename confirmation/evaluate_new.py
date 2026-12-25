"""Run the locked estimators. No fitting or updates to the historical models."""

from concurrent.futures import ProcessPoolExecutor
import sys
from locked import WORK, PROJECTS, CROSS, np, pd, refs, save, verify_lock
from shared import I, J, normalize, stack, alignment, concordance, top, unit
from develop import fast, fitted
from paircover.tail import measure, load_model, combine, protected, rank
from paircover.stability import adaptive, mix, split_reliability
from cohorts import read_cache
import cohorts


def source_scores(x, bank, model, constant, check=False):
    q = stack(x, bank)
    z = alignment(q[0], q[1:].mean(0))
    f = concordance(q[0], q[1:].mean(0))
    X = measure(x, q)
    v = normalize(np.minimum(abs(q), 1.0) ** 1.5)[:, I, J]
    s = dict(
        local=fast(X, "local"),
        local_base=fast(X, "local_base"),
        ridge=X[:, :13] @ model["ridge"],
        fixed=v[0] + v[1:].mean(0),
    )
    s["unprotected"] = combine(
        fast(X, model["model"]), s["ridge"], model["ridge_fraction"]
    )
    s["protected"], w = protected(s["unprotected"], s["local"], z, f, model["amount"])
    b = combine(fast(X, "base"), s["ridge"], model["ridge_fraction"])
    g, _ = protected(b, s["local"], z, f, model["amount"])
    r = split_reliability(x)
    s["fallback"] = mix(s["protected"], s["ridge"], s["fixed"], 0.0)
    s["constant"] = mix(s["protected"], s["ridge"], s["fixed"], constant)
    s["adaptive"] = mix(s["protected"], s["ridge"], s["fixed"], r)
    s["adaptive_base"] = mix(g, s["ridge"], s["fixed"], r)
    if check:
        public, _ = rank(x, bank)
        public["adaptive"], rel = adaptive(x, bank, public)
        assert rel == r
        for k, score in public.items():
            np.testing.assert_allclose(unit(score), unit(s[k]), rtol=1e-9, atol=1e-12)
            np.testing.assert_array_equal(top(score), top(s[k]))
    return s, r, w


def h100(vec, y):
    a = top(vec)
    return int(np.count_nonzero(y[a] < len(y) // 20))


def run(i):
    t = PROJECTS[i][0]
    cohorts.PROCESSED = WORK / "ready"
    src, tgt = read_cache(t, "src"), read_cache(t, "tgt")
    assert src.index.is_monotonic_increasing
    bank = [v.loc[src.index].to_numpy() for v in refs()]
    model = load_model()
    assert all(
        model["experts"][name] == fitted()["experts"][name] for name in model["experts"]
    )
    weights = pd.read_csv(CROSS / "results/stability_dev.csv").reliability
    assert len(weights) == 280
    rng = np.random.default_rng(9906288 + i)
    rows = []
    rot = []
    primary = []
    for d in range(100):
        sub = src.values[:, rng.permutation(src.shape[1])[:20]]
        chosen = np.sort(np.argsort(-sub.var(axis=1), kind="stable")[:300])
        panel = src.index[chosen]
        s, r, w = source_scores(
            sub[chosen], [a[chosen] for a in bank], model, weights.mean(), d == 0
        )
        ok = panel.isin(tgt.index)
        keep = ok[I] & ok[J]
        y = np.abs(np.corrcoef(tgt.loc[panel[ok]].values))[np.triu_indices(ok.sum(), 1)]
        assert len(y) == keep.sum() >= 2000 and np.isfinite(y).all()
        order = np.argsort(-y, kind="stable").argsort()
        if d < 20:
            primary.append((unit(s["protected"])[keep], s["fallback"][keep], order, r))
        for name, score in s.items():
            vec = score[keep]
            idx = top(vec)
            hits = int((order[idx] < len(order) // 20).sum())
            rows.append(
                dict(
                    project=t,
                    draw=d,
                    method=name,
                    hits=hits,
                    strict=int((order[idx] < len(order) // 100).sum()),
                    correlation=unit(y) @ unit(vec),
                    stability=r,
                    retention=w,
                    eligible=len(y),
                )
            )
    for j, (a, b, y, r) in enumerate(primary):
        for shift in range(20):
            v = primary[(j + shift) % 20][3]
            rot.append(
                dict(project=t, draw=j, shift=shift, hits=h100(v * a + (1 - v) * b, y))
            )
    for label, data in [("draws", rows), ("rotations", rot)]:
        pd.DataFrame(data).to_csv(
            WORK / "scores" / (t + "_" + label + ".csv"),
            index=False,
            float_format="%.14g",
        )
    print("completed", t, flush=True)


def merge():
    for tag in ["draws", "rotations"]:
        df = pd.concat(
            [
                pd.read_csv(WORK / "scores" / (row[0] + "_" + tag + ".csv"))
                for row in PROJECTS
            ],
            ignore_index=True,
        )
        assert df.shape[0] == (10000 if tag == "draws" else 4000)
        save(df, tag)


if __name__ == "__main__":
    verify_lock()
    if "--merge" not in sys.argv:
        todo = [
            i
            for i, row in enumerate(PROJECTS)
            if len(sys.argv) == 1 or row[0] in sys.argv
        ]
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(run, todo))
    if len(sys.argv) == 1 or "--merge" in sys.argv:
        merge()
