"""Rescore all unperturbed GEO development draws, including the former test pairs."""

from concurrent.futures import ProcessPoolExecutor
from shared import DEV, geo, pd, OUT, top, save, np
from develop import inputs
from paircover.tail import load_model, combine, protected
from paircover.stability import mix


def score(i):
    t, g = geo(i, False)
    model = load_model()
    stab = pd.read_csv(OUT / "stability_dev.csv")
    rel = stab[stab.task == t].set_index("draw").reliability
    out = []
    for d, names, q, x, keep, y, order in g:
        s, z, f, old = inputs(q, x)
        s["rank"] = combine(s[model["model"]], s["ridge"], model["ridge_fraction"])
        s["protected"], _ = protected(s["rank"], s["local"], z, f, model["amount"])
        s["adaptive"] = mix(s["protected"], s["ridge"], s["fixed"], rel[d])
        s["constant"] = mix(
            s["protected"], s["ridge"], s["fixed"], stab.reliability.mean()
        )
        labels = (
            "local",
            "fixed",
            "ridge",
            "rank",
            "protected",
            "constant",
            "adaptive",
        )
        hits = {
            k: int((order[top(s[k][keep])] < len(order) // 20).sum()) for k in labels
        }
        hits["rc1"] = int(
            (
                order[np.searchsorted(np.flatnonzero(keep), old.select(keep))]
                < len(order) // 20
            ).sum()
        )
        out.append(dict(task=t, draw=d, **hits))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(
            [r for rows in pool.map(score, range(len(DEV))) for r in rows]
        )
    h = pd.read_csv(OUT / "calibration.csv")
    np.testing.assert_array_equal(h[h.amount == 1].hits, df.protected)
    save(df, "clean_draws")
    summary = df.groupby("task").mean().drop(columns=["draw"])
    save(summary.reset_index(), "clean_projects")
    print(summary.round(3).to_string())
    print(summary.mean().round(3))
    print(summary.loc[["breast2", "medulloblastoma2"]].mean().round(3))
