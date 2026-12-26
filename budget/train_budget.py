from history_data import *
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier
from fit_edges import export
import json


def fit_folds(fold):
    d = historical()
    x = d[list(m.SUPPORT)].values
    mu = np.empty_like(x)
    for k, ix in d.groupby("group").indices.items():
        mu[ix] = x[ix].T.mean(1)
    tr = (d.fold != fold).values
    a = d[tr]
    w = len(a) / (
        a.project.nunique() * a.groupby("project").project.transform("size").values
    )
    fit = {"columns": list(m.SUPPORT)}
    for head, features in [
        ("absolute", x),
        ("relative", np.column_stack([x - mu, mu])),
    ]:
        h = HistGradientBoostingClassifier(
            max_iter=55,
            learning_rate=0.09,
            max_leaf_nodes=9,
            l2_regularization=12,
            early_stopping=False,
            min_samples_leaf=100,
            random_state=4,
        )
        h.fit(features[tr], a.label, sample_weight=w)
        fit[head] = export(h)
        pred = features[~tr] if fold != -1 else features[:1000]
        np.testing.assert_allclose(
            h.predict_proba(pred)[:, 1], m.evaluate(pred, fit[head]), rtol=0, atol=2e-14
        )
        if fold != -1:
            np.save(WORK / f"{head}{fold}.npy", h.predict_proba(pred)[:, 1])
    if fold == -1:
        (WORK / "heads.json").write_text(
            json.dumps(fit, separators=(",", ":"), allow_nan=False) + "\n"
        )
    print(fold, len(a), flush=True)


def oof(d):
    r = np.zeros((len(d), 2))
    for i in range(5):
        for j, head in enumerate(["absolute", "relative"]):
            r[d.fold == i, j] = np.load(WORK / f"{head}{i}.npy")
    return r


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("BUDGET_JOBS", "4"))) as p:
        list(p.map(fit_folds, [0, 1, 2, 3, 4, -1]))
