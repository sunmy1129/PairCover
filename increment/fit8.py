"""Grouped refits of identical learning rules before and after adding endpoint measurements."""

from common8 import *
from fit_edges import export
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor

VIEWS = {"original": 0, "extended": 20, "source": 6}


def augmented():
    d = base()
    with np.load(OUT / "historical.npz") as pack:
        assert list(pack["columns"]) == list(ep.COLUMNS)
        d[list(ep.COLUMNS)] = pack["features"].astype(float)
        d["edge"] = pack["pool"]
    return d


def fit(job):
    name, fold = job
    d = augmented()
    columns = list(m.SUPPORT) + list(ep.COLUMNS[: VIEWS[name]])
    raw = d[columns].to_numpy()
    mu = np.empty_like(raw)
    for rows in d.groupby("group", sort=False).indices.values():
        mu[rows] = raw[rows].T.mean(1)
    train = d.fold.values != fold
    sub = d.loc[train]
    weights = len(sub) / (
        sub.project.nunique() * sub.groupby("project").project.transform("size").values
    )
    result = {"columns": columns}
    pred = []
    for key, x in [("absolute", raw), ("relative", np.column_stack([raw - mu, mu]))]:
        est = HistGradientBoostingClassifier(
            max_iter=55,
            learning_rate=0.09,
            max_leaf_nodes=9,
            l2_regularization=12,
            early_stopping=False,
            min_samples_leaf=100,
            random_state=4,
        )
        est.fit(x[train], sub.label.to_numpy(), sample_weight=weights)
        result[key] = export(est)
        test = x[~train] if fold >= 0 else x[:2000]
        p = est.predict_proba(test)[:, 1]
        np.testing.assert_allclose(p, m.evaluate(test, result[key]), rtol=0, atol=2e-14)
        pred.append(p)
        print(name, fold, key, flush=True)
    if fold == -1:
        (WORK / (name + ".json")).write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
        )
    else:
        np.save(WORK / f"{name}_{fold}.npy", np.array(pred).T)


def oof(d, name):
    v = np.zeros((len(d), 2))
    for f in range(5):
        v[d.fold == f] = np.load(WORK / f"{name}_{f}.npy")
    return v


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "5"))) as pool:
        list(pool.map(fit, [(name, f) for name in VIEWS for f in [0, 1, 2, 3, 4, -1]]))
