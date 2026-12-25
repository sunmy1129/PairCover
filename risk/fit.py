"""Project-balanced penalized log loss, with no fitting of the upstream predictors."""

import json, sys, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from paircover.risk import EXCHANGE, PANEL, RANKS, predict, select

RESULTS = HERE / "results"
OUT = Path(os.environ.get("RISK_OUT", RESULTS))
OUT.mkdir(parents=True, exist_ok=True)
ID = ["project", "draw"]


def read():
    a = pd.read_csv(RESULTS / "panels.csv")
    b = pd.read_csv(RESULTS / "swaps.csv.gz")
    b = b.merge(a[ID + list(PANEL)], on=ID, validate="many_to_one", how="left")
    assert not a.duplicated(ID).any() and not b.duplicated(ID + ["swap"]).any()
    s = (
        b.groupby(ID)
        .change.agg(["sum", "size"])
        .reindex(a.set_index(ID).index, fill_value=0)
    )
    np.testing.assert_array_equal(s["sum"], a.adaptive - a.ridge)
    np.testing.assert_array_equal(s["size"], a.changes)
    assert (
        b.change.isin([-1, 0, 1]).all() and len(a) == 1360 and a.project.nunique() == 28
    )
    return a, b


def train(df, cols, y, classes, penalty):
    x = df[list(cols)].to_numpy(float)
    y = np.eye(classes)[np.asarray(y, int)]
    w = 1 / df.groupby("project").project.transform("size").to_numpy(float)
    w /= w.sum()
    mu = w @ x
    scale = np.sqrt(w @ (x - mu) ** 2)
    scale[scale < 1e-9] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - mu) / scale])

    def loss(flat):
        b = flat.reshape(z.shape[1], classes)
        logits = z @ b
        err = logsumexp(logits, axis=1) - (logits * y).sum(axis=1)
        grad = z.T @ (w[:, None] * (softmax(logits, axis=1) - y))
        grad[1:] += penalty * b[1:]
        return w @ err + 0.5 * penalty * np.sum(b[1:] ** 2), grad.ravel()

    sol = minimize(
        loss,
        np.zeros(z.shape[1] * classes),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 500},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    b = sol.x.reshape(z.shape[1], classes)
    return dict(
        features=list(cols),
        center=mu.tolist(),
        scale=scale.tolist(),
        coef=b[1:].tolist(),
        intercept=b[0].tolist(),
        base_rate=(w @ y).tolist(),
        penalty=penalty,
    )


def fit(p, e):
    assert set(p.project) == set(e.project)
    return dict(
        projects=sorted(set(p.project)),
        fixed_weight=float(
            pd.read_csv(
                ROOT / "crossplatform/results/stability_dev.csv"
            ).reliability.mean()
        ),
        panel=train(p, PANEL, p.adaptive < p.ridge, 2, 0.1),
        exchange=train(e, EXCHANGE, e.change + 1, 3, 0.01),
        ranking=train(e, RANKS, e.change + 1, 3, 0.01),
    )


def apply(p, e, model):
    assert set(p.project).isdisjoint(model["projects"])
    p = p.reset_index(drop=True).copy()
    e = e.reset_index(drop=True).copy()
    p["panel_risk"] = predict(model["panel"], p[list(PANEL)])[:, 1]
    p.loc[p.changes == 0, "panel_risk"] = 0.0
    p["null_risk"] = model["panel"]["base_rate"][1]
    prob = predict(model["exchange"], e[list(EXCHANGE)])
    simple = predict(model["ranking"], e[list(RANKS)])
    for j, col in enumerate(["loss", "tie", "gain"]):
        e[col] = prob[:, j]
        e["null_" + col] = model["exchange"]["base_rate"][j]
    e["chosen"] = 0
    ids = e.groupby(ID, sort=False).indices
    records = []
    for row in p.itertuples():
        ii = ids.get((row.project, row.draw), np.array([], int))
        v = prob[ii]
        m = len(ii)
        target = e.change.values[ii]
        strict = e.strict_change.values[ii]
        pick = select(v)
        e.loc[ii[pick], "chosen"] = 1
        k = len(pick)
        data = dict(
            swaps=k,
            pred_loss=v[pick, 0].sum(),
            pred_gain=v[pick, 2].sum(),
            lost=int((target[pick] < 0).sum()),
            gained=int((target[pick] > 0).sum()),
            uniform=row.ridge + (k * target.mean() if m else 0),
        )
        for label, loc in dict(
            risk=pick,
            first_k=np.arange(k),
            first_10=np.arange(min(m, 10)),
            ranks_only=select(simple[ii]),
            cap_only=select(v, budget=None),
            unlimited=select(v, cap=100, budget=None),
        ).items():
            data[label] = row.ridge + int(target[loc].sum())
            data[label + "_strict"] = row.ridge_strict + int(strict[loc].sum())
            data[label + "_count"] = len(loc)
        records.append(data)
    return pd.concat([p, pd.DataFrame(records)], axis=1), e[
        ID
        + [
            "swap",
            "change",
            "chosen",
            "loss",
            "tie",
            "gain",
            "null_loss",
            "null_tie",
            "null_gain",
        ]
    ]


def run(data=None):
    p, e = read() if data is None else data
    folds = []
    rows = []
    ledger = []
    for test in ["later"] + sorted(set(p.project)):
        recent = test == "later"
        held = set(p.loc[p.group == "later", "project"]) if recent else {test}
        mode = "later" if recent else "lopo"
        pt = p.project.isin(held)
        et = e.project.isin(held)
        model = fit(p[(~pt) & (p.draw < 20)], e[(~et) & (e.draw < 20)])
        if recent:
            (OUT / "risk.json").write_text(
                json.dumps(model, indent=2, allow_nan=False) + "\n"
            )
        for t in sorted(held):
            folds.append(dict(mode=mode, test=t, training=" ".join(model["projects"])))
        a, b = apply(
            p[pt & (recent | (p.draw < 20))], e[et & (recent | (e.draw < 20))], model
        )
        rows.append(a.assign(mode=mode))
        ledger.append(b.assign(mode=mode))
    for file, dfs in [
        ("decisions.csv", rows),
        ("exchange_predictions.csv.gz", ledger),
        ("folds.csv", [pd.DataFrame(folds)]),
    ]:
        pd.concat(dfs).to_csv(
            OUT / file,
            index=False,
            float_format="%.12g",
            compression=dict(method="gzip", mtime=0) if file.endswith("gz") else None,
        )


if __name__ == "__main__":
    run()
