"""Evaluate candidate designs on the fourteen previously examined GEO pairs."""

from concurrent.futures import ProcessPoolExecutor
from shared import (
    np,
    pd,
    json,
    geo,
    top,
    save,
    unit,
    OUT,
    DEV,
    RC1,
    LEGACY,
    I,
    J,
    normalize,
    alignment,
    concordance,
    predict_features,
)
from paircover.tail import probability
from scipy.special import expit
from functools import lru_cache


@lru_cache(None)
def fitted():
    model = json.loads((OUT / "models.json").read_text())
    if (OUT / "ablations.json").exists():
        model["experts"].update(json.loads((OUT / "ablations.json").read_text()))
    return model


@lru_cache(None)
def compile_trees(name):
    # Optional fast path for the pinned research environment. No loading pickles.
    from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
    from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE

    trees = []
    for raw in fitted()["experts"][name]["trees"]:
        a = np.zeros(len(raw), dtype=PREDICTOR_RECORD_DTYPE)
        for j, (col, t, l, r, value) in enumerate(raw):
            assert 0 <= col < 37 and 0 <= l < len(a) and 0 <= r < len(a)
            leaf = l == j == r
            assert leaf or (l > j and r > j)
            a["is_leaf"][j] = leaf
            a["feature_idx"][j] = col
            a["num_threshold"][j] = t
            a["left"][j] = l
            a["right"][j] = r
            a["value"][j] = value
        empty = np.empty((0, 8), dtype=np.uint32)
        trees.append(TreePredictor(a, empty, empty))
    return trees


def fast(x, name, check=False):
    fit = fitted()["experts"][name]
    v = np.full(len(x), fit["offset"])
    for tree in compile_trees(name):
        v += tree.predict(
            x,
            np.empty((0, 8), dtype=np.uint32),
            np.zeros(x.shape[1], dtype=np.uint32),
            1,
        )
    prob = expit(v)
    if check:
        np.testing.assert_allclose(
            prob[::103], probability(x[::103], fit), rtol=1e-11, atol=1e-12
        )
    return prob


def inputs(q, x, check=False):
    raw = x[:, :13]
    v = normalize(np.minimum(abs(q), 1.0) ** 1.5)[:, I, J]
    z = alignment(q[0], q[1:].mean(0))
    f = concordance(q[0], q[1:].mean(0))
    before = predict_features(x[:, :21], z, RC1, f)
    scores = dict(
        source=v[0],
        bank=v[1:].mean(0),
        fixed=v[0] + v[1:].mean(0),
        ridge=raw @ fitted()["ridge"],
        legacy=raw @ LEGACY,
        prior_local=before.scores["local"],
        logistic=before.scores["plain"],
    )
    for key in ["base", "old", "local", "no_bank", "no_source", "full"]:
        scores[key] = fast(x, key, check)
    return scores, z, f, before


def develop(i):
    task, g = geo(i, False)
    rows = []
    for d, genes, q, x, keep, y, order in g:
        scores, z, f, old = inputs(q, x, d == 0 and i == 0)
        for name in ["base", "full", "old", "no_bank", "no_source"]:
            for a in [0, 0.25, 0.50, 0.75]:
                v = (1 - a) * unit(scores[name]) + a * unit(scores["ridge"])
                scores[f"{name}_{a}"] = v
        for name, vec in scores.items():
            idx = top(vec[keep])
            rows.append(
                dict(
                    task=task,
                    draw=d,
                    method=name,
                    hits=(order[idx] < len(y) // 20).sum(),
                    strict=(order[idx] < len(y) // 100).sum(),
                    z=z,
                    f=f,
                )
            )
    print("dev", task, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(
            [row for batch in pool.map(develop, range(len(DEV))) for row in batch]
        )
    save(df, "development")
    print(
        df.groupby("method")[["hits", "strict"]]
        .mean()
        .sort_values("hits", ascending=False)
        .round(3)
    )
