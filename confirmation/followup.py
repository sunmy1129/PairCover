"""Post hoc retrieval diagnostics. Frozen results are checked and never overwritten."""

from concurrent.futures import ProcessPoolExecutor
from locked import refs, WORK, OUT, PROJECTS, pd, np, verify_lock, save, CROSS
from evaluate_new import source_scores, h100
from agreement import mix_scores, alignment_factor, score
from shared import DEV, I, J, stack, measure
from paircover.tail import load_model
from develop import fast
from stability_dev import sources, CACHE
from cohorts import read_cache
from inference import tabulate
import cohorts


def dev(i):
    t, g, *_ = DEV[i]
    src = pd.read_pickle(CACHE / g)
    model = load_model()
    rows = []
    for d, (names, mat) in enumerate(sources(src, 202612200 + i)):
        x = measure(mat, stack(mat, [b.loc[names].values for b in refs()]))
        c = alignment_factor(fast(x, "local"), x[:, :13] @ model["ridge"])
        rows.append(dict(task=t, draw=d, c=c))
    return rows


def diagnostic(i):
    t = PROJECTS[i][0]
    cohorts.PROCESSED = WORK / "ready"
    x, y = read_cache(t, "src"), read_cache(t, "tgt")
    bank = [j.loc[x.index].values for j in refs()]
    model = load_model()
    rng = np.random.default_rng(9906288 + i)
    prior = pd.read_csv(OUT / "draws.csv")
    prior = prior[prior.project == t].set_index(["draw", "method"])
    const = pd.read_csv(OUT / "posthoc_dev.csv").c.mean()
    static = pd.read_csv(CROSS / "results/stability_dev.csv").reliability.mean()
    rows = []
    for d in range(100):
        z = x.values[:, rng.permutation(x.shape[1])[:20]]
        take = np.sort(np.argsort(-z.var(1), kind="stable")[:300])
        s, r, w = source_scores(z[take], [b[take] for b in bank], model, static)
        s["agreement"], c = score(
            s["local"], s["ridge"], s["adaptive"], s["unprotected"]
        )
        for k, v in [("half", 0.5), ("matched_constant", const)]:
            s[k] = mix_scores(s["adaptive"], s["unprotected"], v)
        genes = x.index[take]
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        actual = abs(np.corrcoef(y.loc[genes[ok]].values))[np.triu_indices(ok.sum(), 1)]
        order = np.argsort(-actual, kind="stable").argsort()
        for k in [
            "adaptive",
            "unprotected",
            "ridge",
            "local",
            "agreement",
            "half",
            "matched_constant",
        ]:
            v = s[k][keep]
            h = h100(v, order)
            if k in ("adaptive", "unprotected", "ridge", "local"):
                assert h == prior.loc[(d, k), "hits"]
            rows.append(dict(project=t, draw=d, method=k, hits=h, c=c))
    print(t, flush=True)
    return rows


def batch(pool, fn, n):
    return pd.DataFrame([r for rows in pool.map(fn, range(n)) for r in rows])


if __name__ == "__main__":
    verify_lock()
    with ProcessPoolExecutor(5) as pool:
        save(batch(pool, dev, len(DEV)), "posthoc_dev")
        df = batch(pool, diagnostic, len(PROJECTS))
    save(df, "posthoc_draws")
    for size in [20, 100]:
        a, b = tabulate(df[df.draw < size])
        save(a.reset_index(), f"posthoc_projects_{size}")
        save(b.reset_index(), f"posthoc_summary_{size}")
        print(b)
