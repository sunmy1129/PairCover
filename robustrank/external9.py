"""Construct predictors, then separately join the outcomes on a fixed study roster."""

from common9 import *
from intake9 import refs, DRAWS
from paircover import context_rank as model
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor


def tasks():
    return [
        (r.block, r.site, d, r.seed + d, r.platform_a != r.platform_b)
        for r in pd.read_csv(BASE / "results/sites.csv").itertuples()
        for d in range(2)
    ]


def cache(site, d):
    with np.load(WORK / f"{site}_{d}.npz", allow_pickle=False) as z:
        return pd.DataFrame(z["X"], index=z["genes"]), z["samples"]


def rank(x, mask, pool):
    a = np.corrcoef(x)[np.triu_indices(len(x), 1)]
    assert len(a) == mask.sum() >= 2000 and np.isfinite(a).all()
    order = np.argsort(-np.abs(a), kind="stable")
    p = np.searchsorted(np.flatnonzero(mask), pool)
    r = np.empty(len(order), dtype="u2")
    r[order] = np.arange(1, len(order) + 1)
    return r[p], np.sign(a[p])


def make(task):
    block, site, d, seed, shift = task
    src, draws = cache(site, d)
    tgt, _ = cache(site, 1 - d)
    rng = np.random.default_rng(seed)
    result = []
    bank = [v.loc[src.index].values for v in refs()]
    for j, idx in enumerate(draws):
        np.testing.assert_array_equal(idx, rng.permutation(src.shape[1])[:20])
        s = src.values[:, idx]
        pos = np.sort(np.argsort(-s.var(1), kind="stable")[:300])
        genes = src.index[pos]
        ok = genes.isin(tgt.index)
        keep = ok[ctx.I] & ok[ctx.J]
        x = np.ascontiguousarray(s[pos])
        b = [np.ascontiguousarray(z[pos]) for z in bank]
        pool, F = budget.panel(x, b, keep)
        E = ep.features(x, b, pool)
        A = ctx.archive_features(x, panels(genes), pool, normalized=True)
        features = model.combine(F, E, A)
        fixed = F[:, m.NAMES.index("constant")]
        chosen = model.select(features, fixed, pool)["chosen"]
        assert keep[pool].all() and (np.diff(pool) > 0).all()
        y = tgt.loc[genes[ok]].values
        r, sign = rank(y, keep, pool)
        sr, _ = rank(rankdata(y, axis=1), keep, pool)
        same = (sign * np.sign(np.corrcoef(x)[ctx.I[pool], ctx.J[pool]])) > 0
        result.append(
            dict(
                block=block,
                site=site,
                direction=d,
                seed=seed,
                shift=shift,
                draw=j,
                eligible=int(keep.sum()),
                genes=genes.tolist(),
                pool=pool.astype("u2"),
                features=features,
                fixed=fixed,
                chosen=chosen.astype("u2"),
                rank=r,
                spearman=sr,
                concordant=same,
            )
        )
    print(site, d, flush=True)
    return result


def run():
    with ProcessPoolExecutor(JOBS) as proc:
        rows = [r for batch in proc.map(make, tasks()) for r in batch]
    arrays = {
        k: (
            np.concatenate
            if k in ["pool", "features", "fixed", "rank", "spearman", "concordant"]
            else np.asarray
        )([r[k] for r in rows])
        for k in rows[0]
    }
    arrays["offsets"] = np.r_[0, np.cumsum([len(r["pool"]) for r in rows])]
    assert len(rows) == DRAWS * len(tasks())
    path = OUT / "new.npz"
    if "--write" in sys.argv:
        np.savez_compressed(path, **arrays)
    with np.load(path) as t:
        for k, a in arrays.items():
            if a.dtype.kind == "f":
                np.testing.assert_allclose(a, t[k], rtol=1e-6, atol=1e-7)
            else:
                np.testing.assert_array_equal(a, t[k])


if __name__ == "__main__":
    run()
