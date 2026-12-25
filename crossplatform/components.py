"""Post hoc matched refits for the source scorer. All 18 comparisons are descriptive."""

from concurrent.futures import ProcessPoolExecutor
from shared import pd, np, OUT, json, panels, top, save, alignment, concordance
from extension import ALL
from cohorts import read_cache
from develop import fast, fitted
from paircover.tail import combine, protected, load_model


def run(i):
    group, t, _, _ = ALL[i]
    model = load_model()
    fitted()["experts"].update(json.loads((OUT / "local_models.json").read_text()))
    src, tgt = read_cache(t, "src"), read_cache(t, "tgt")
    rows = []
    for d, names, q, x, keep, y, order in panels(src, tgt, 9906270 + i):
        scores = {
            k: fast(x, k, d == 0)
            for k in ["local", "local_base", "local_delete", "local_robust"]
        }
        ridge = x[:, :13] @ model["ridge"]
        z = alignment(q[0], q[1:].mean(0))
        f = concordance(q[0], q[1:].mean(0))
        for view, on, off in [
            ("base", "guard_base", "all_base"),
            (model["model"], "protected", "guard_ablated_local"),
        ]:
            raw = combine(fast(x, view), ridge, model["ridge_fraction"])
            for label, anchor in [(on, "local"), (off, "local_base")]:
                scores[label], _ = protected(raw, scores[anchor], z, f, model["amount"])
        hits = {
            k: int((order[top(v[keep])] < len(y) // 20).sum())
            for k, v in scores.items()
        }
        rows.append(dict(group=group, project=t, draw=d, **hits))
    print(t, flush=True)
    return rows


def summarize(df):
    keys = ["group", "project", "draw"]
    prior = pd.read_csv(OUT / "draws.csv").pivot(
        index=keys, columns="method", values="hits"
    )
    extra = pd.read_csv(OUT / "extra_draws.csv").pivot(
        index=keys, columns="method", values="hits"
    )
    for p in [prior, extra]:
        common = p.columns.intersection(df.columns)
        np.testing.assert_array_equal(
            p[common], df.set_index(keys).loc[p.index, common]
        )
    by = df.groupby(keys[:2]).mean().drop(columns="draw")
    differences = []
    for a, b in [
        ("local", "local_base"),
        ("local", "local_delete"),
        ("local", "local_robust"),
        ("local_delete", "local_base"),
        ("local_robust", "local_base"),
        ("protected", "guard_ablated_local"),
        ("guard_base", "all_base"),
        ("protected", "guard_base"),
    ]:
        for g, p in by.groupby(level=0):
            x = (p[a] - p[b]).to_numpy()
            loo = (x.sum() - x) / (len(x) - 1)
            differences.append(
                dict(
                    group=g,
                    left=a,
                    right=b,
                    mean=x.mean(),
                    positive=(x > 1e-10).sum(),
                    negative=(x < -1e-10).sum(),
                    loo_min=loo.min(),
                    loo_max=loo.max(),
                )
            )
    return by.reset_index(), pd.DataFrame(differences)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([r for rows in pool.map(run, range(len(ALL))) for r in rows])
    p, s = summarize(df)
    save(df, "components")
    save(p, "component_projects")
    save(s, "component_effects")
