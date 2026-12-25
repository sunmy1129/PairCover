"""Study-balanced tail classification with candidate-weighted sampling."""

from concurrent.futures import ProcessPoolExecutor
from shared import (
    HIST,
    WORK,
    OUT,
    json,
    np,
    geo,
    top,
    COLUMNS,
    VIEWS,
    RC1,
    center_columns,
)
from paircover.predict import coefficients
from paircover.tail import probability


def sample(i):
    task, gen = geo(i, True)
    rows = []
    for d, names, q, x, keep, y, order in gen:
        z = x[keep]
        u = center_columns(z[:, :13])
        stats = np.column_stack((u.T @ u, u.T @ y))
        # Sampling depends on historical inputs alone. No rank labels are used here.
        idx = np.unique(
            np.concatenate(
                [
                    top(z[:, 0], 640),
                    top(z[:, 5], 640),
                    top(z[:, 0] + z[:, 5], 640),
                    top(z[:, 9], 640),
                ]
            )
        )
        rng = np.random.default_rng(44301 + 1000 * i + d)
        rest = np.setdiff1d(np.arange(len(z)), idx)
        idx = np.r_[idx, rng.choice(rest, 4096 - len(idx), replace=False)]
        rows.append((z[idx], order[idx] < len(order) // 20, stats))
    np.savez(
        WORK / "learning" / (task + ".npz"),
        x=np.vstack([v[0] for v in rows]),
        y=np.concatenate([v[1] for v in rows]),
        stats=np.mean([v[2] for v in rows], 0),
    )
    print("prepared", task, flush=True)


def train(name):
    from sklearn.ensemble import HistGradientBoostingClassifier

    cols = VIEWS[name]
    sets = [np.load(WORK / "learning" / (t[0] + ".npz")) for t in HIST]
    x = np.vstack([s["x"][:, cols] for s in sets])
    y = np.concatenate([s["y"] for s in sets])
    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.075,
        max_leaf_nodes=11,
        max_depth=4,
        min_samples_leaf=300,
        l2_regularization=12,
        early_stopping=False,
        random_state=42,
    )
    model.fit(x, y)
    trees = []
    for entry in model._predictors:
        tree = []
        for j, node in enumerate(entry[0].nodes):
            leaf = node["is_leaf"]
            tree.append(
                [
                    int(cols[node["feature_idx"]]) if not leaf else 0,
                    float(node["num_threshold"]),
                    j if leaf else int(node["left"]),
                    j if leaf else int(node["right"]),
                    float(node["value"]),
                ]
            )
        trees.append(tree)
    record = dict(offset=float(model._baseline_prediction[0, 0]), depth=4, trees=trees)
    sample = sets[0]["x"][::7]
    np.testing.assert_allclose(
        probability(sample, record),
        model.predict_proba(sample[:, cols])[:, 1],
        atol=1e-12,
    )
    print("fit", name, flush=True)
    return record


if __name__ == "__main__":
    import sys

    with ProcessPoolExecutor(max_workers=4) as pool:
        if "--cached" not in sys.argv:
            list(pool.map(sample, range(len(HIST))))
        stats = [np.load(WORK / "learning" / (t[0] + ".npz"))["stats"] for t in HIST]
        ridge = coefficients([(s[:, :-1], s[:, -1]) for s in stats])
        np.testing.assert_allclose(ridge, RC1["ridge"], atol=1e-10, rtol=0)
        experts = dict(zip(VIEWS, pool.map(train, VIEWS)))
    path = OUT / "models.json"
    path.write_text(
        json.dumps(
            dict(columns=COLUMNS, experts=experts, ridge=ridge.tolist()),
            separators=(",", ":"),
        )
        + "\n"
    )
