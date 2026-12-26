from extract_edges import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from scipy.optimize import minimize
from scipy.special import expit
import numpy as np
from collections import defaultdict

cols = list(model.NAMES)
variants = {
    "ranking": cols[:9],
    "compact": [
        "ridge",
        "log_constant",
        "log_adaptive",
        "unprotected",
        "local",
        "vote",
        "margin",
        "local_n",
        "lower",
        "near",
        "support_mean",
        "relative",
        "sign",
        "coherent",
    ],
    "support": [
        "ridge",
        "log_constant",
        "log_adaptive",
        "unprotected",
        "local",
        "strength",
        "leverage",
        "s_vote",
        "vote",
        "margin",
        "lower",
        "upper",
        "local_n",
        "sign",
        "coherent",
        "local_core",
        "bank_core",
        "support_mean",
        "support_min",
        "neighbor",
        "end",
        "relative",
        "triangles",
        "jack",
        "near",
    ],
    "full": cols,
}


def get(test=False):
    names = [a[0] for a in tasks(test)]
    tab = pd.concat(
        [pd.read_pickle(WORK / "panels" / (name + ".pkl")) for name in names],
        ignore_index=True,
    )
    key = tab.project + "_" + tab.draw.astype(str)
    tab["group"] = pd.factorize(key)[0]
    tab["label"] = tab["rank"] <= tab.eligible // 20
    tab["strict"] = tab["rank"] <= tab.eligible // 100
    return tab


def train(x, y, weight, pen):
    w = weight / weight.sum()
    mu = w @ x
    sd = np.maximum(np.sqrt(w @ ((x - mu) ** 2)), 1.0e-8)
    X = np.column_stack([np.ones(len(y)), np.clip((x - mu) / sd, -5, 5)])

    def obj(b):
        z = X @ b
        reg = pen * b
        reg[0] = 0
        return (
            w @ (np.logaddexp(0, z) - y * z) + 0.5 * (b @ reg),
            X.T @ (w * (expit(z) - y)) + reg,
        )

    fit = minimize(
        obj,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1.0e-10, maxiter=200),
    )
    assert fit.success, fit.message
    return dict(
        center=mu.tolist(),
        scale=sd.tolist(),
        intercept=fit.x[0],
        coef=fit.x[1:].tolist(),
    )


def predict(x, h):
    return expit(
        np.clip((x - h["center"]) / h["scale"], -5, 5) @ h["coef"] + h["intercept"]
    )


def run(par):
    name, kind = par
    df = get()
    y = df.label.values.astype(float)
    cols = variants[name]
    raw = df[cols].values
    mu = df.groupby("group")[cols].transform("mean").values
    x = raw if kind in ("basic", "trees") else np.column_stack([raw - mu, mu])
    if kind == "within":
        x = raw - mu
    test = np.zeros(len(df))
    codes = pd.factorize(df.project, sort=True)[0]
    weights = 1 / np.bincount(codes)[codes]
    for f in range(6):
        idx = codes % 6 == f
        if kind in ("trees", "learn"):
            est = HGB(
                max_iter=55,
                learning_rate=0.09,
                max_leaf_nodes=9,
                l2_regularization=12,
                early_stopping=False,
                min_samples_leaf=100,
                random_state=4,
            )
            est.fit(x[~idx], y[~idx], sample_weight=weights[~idx] * len(y) / 31)
            test[idx] = est.predict_proba(x[idx])[:, 1]
        else:
            fit = train(
                x[~idx], y[~idx], weights[~idx], 0.015 if kind != "weak" else 0.003
            )
            test[idx] = predict(x[idx], fit)
    tag = name + "_" + kind
    np.save(WORK / (tag + ".npy"), test)
    print(tag, round(np.mean((test - y) ** 2), 5), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(
            pool.map(
                run,
                [
                    (name, kind)
                    for name in variants
                    for kind in [
                        "basic",
                        "within",
                        "separate",
                        "weak",
                        "trees",
                        "learn",
                    ]
                ],
            )
        )
