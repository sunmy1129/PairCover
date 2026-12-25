"""Diagnostic stability gate and controls, with predeclared additional archived comparisons."""

from concurrent.futures import ProcessPoolExecutor
from shared import (
    np,
    pd,
    OUT,
    save,
    unit,
    top,
    panels,
    normalize,
    I,
    J,
    alignment,
    concordance,
)
from cohorts import TASKS, read_cache
from extra_data import EXTRA
from develop import fast
from paircover.tail import combine, protected, load_model
from paircover.stability import split_reliability, mix
from stability_dev import sources
from evaluate import summarize

ALL = TASKS + [("extension", *r) for r in EXTRA]


def run(i):
    group, t, g, _ = ALL[i]
    model = load_model()
    src, tgt = read_cache(t, "src"), read_cache(t, "tgt")
    seed = 9906270 + i
    static = pd.read_csv(OUT / "stability_dev.csv").reliability.mean()
    rows = []
    for (d, genes, q, x, keep, y, order), (names, mat) in zip(
        panels(src, tgt, seed), sources(src, seed), strict=True
    ):
        assert genes.equals(names)
        rel = split_reliability(mat)
        v = normalize(np.minimum(abs(q), 1.0) ** 1.5)[:, I, J]
        z = alignment(q[0], q[1:].mean(0))
        f = concordance(q[0], q[1:].mean(0))
        s = dict(
            source=v[0],
            ridge=x[:, :13] @ model["ridge"],
            fixed=v[0] + v[1:].mean(0),
            local=fast(x, "local"),
        )
        s["rank"] = combine(
            fast(x, model["model"]), s["ridge"], model["ridge_fraction"]
        )
        s["protected"], r = protected(s["rank"], s["local"], z, f, model["amount"])
        base = combine(fast(x, "base"), s["ridge"], model["ridge_fraction"])
        s["guard_base"], _ = protected(base, s["local"], z, f, model["amount"])
        for key, value in (("adaptive", rel), ("constant", static), ("fallback", 0.0)):
            s[key] = mix(s["protected"], s["ridge"], s["fixed"], value)
        s["adaptive_base"] = mix(s["guard_base"], s["ridge"], s["fixed"], rel)
        local = top(s["local"][keep])
        for key, score in s.items():
            idx = top(score[keep])
            ranks = order[idx]
            rows.append(
                dict(
                    group=group,
                    project=t,
                    draw=d,
                    method=key,
                    retention=r,
                    concordance=f,
                    z=z,
                    changed=int(100 - np.isin(idx, local).sum()),
                    stability=rel,
                    hits=int((ranks < len(order) // 20).sum()),
                    strict=int((ranks < len(order) // 100).sum()),
                    correlation=unit(y) @ unit(score[keep]),
                )
            )
    print(t, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([r for rows in pool.map(run, range(len(ALL))) for r in rows])
    keys = ["project", "method", "draw"]
    prior = pd.read_csv(OUT / "draws.csv").set_index(keys)
    view = df[
        (df.group != "extension")
        & df.method.isin(
            ["protected", "ridge", "guard_base", "rank", "local", "source", "fixed"]
        )
    ].set_index(keys)
    np.testing.assert_array_equal(
        prior.loc[view.index].hits.to_numpy(), view.hits.to_numpy()
    )
    projects, summary = summarize(df)
    save(df, "extra_draws")
    save(projects, "extra_projects")
    save(summary, "extra_summary")
