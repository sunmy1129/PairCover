from screen import *
from paircover import conditional, calibration
from learn import getfit, fit_one, split, outcome


def ledger():
    rows = []
    for tag in ["dev", "test"]:
        rows.append(
            pd.read_csv(ROOT / "conditional" / f"results/{tag}_exchanges.csv.gz")
        )
    return pd.concat(rows, ignore_index=True)


def baselines(e):
    results = {}
    codes = pd.factorize(e.project, sort=True)[0]
    for f in range(6):
        idx = codes % 6 == f
        tr = e[~idx]
        Z, p = split(e[idx])
        b = calibration.transform(
            p, [fit_one(split(tr)[1], outcome(tr) + 1, tr.project)]
        )
        pred = [
            conditional.predict(Z, p, getfit(tr, k, 0.03))
            for k in ["full", "relative", "score"]
        ]
        for name, q in [
            ("pooled", b),
            ("simplified", 0.25 * b + 0.75 * pred[2]),
            ("joint", 0.25 * b + 0.375 * (pred[0] + pred[1])),
        ]:
            results.setdefault(name, np.empty(len(e)))[idx] = q[:, 0]
    return results


import json


def export(est):
    return dict(
        offset=float(est._baseline_prediction.item()),
        trees=[
            [
                [
                    float(n["value"]),
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                    int(n["is_leaf"]),
                ]
                for n in t[0].nodes
            ]
            for t in est._predictors
        ],
    )


def train_model(d, names):
    # Use the same column-wise operation at fit and prediction for reproducibility.
    x = d[names].values
    avg = np.empty_like(x)
    for key, idx in d.groupby("group").indices.items():
        avg[idx] = x[idx].T.mean(1)
    result = {"columns": names}
    w = len(d) / (
        d.project.nunique() * d.groupby("project").project.transform("size").values
    )
    for head, design in [
        ("absolute", x),
        ("relative", np.column_stack([x - avg, avg])),
    ]:
        est = HGB(
            max_iter=55,
            learning_rate=0.09,
            max_leaf_nodes=9,
            l2_regularization=12,
            early_stopping=False,
            min_samples_leaf=100,
            random_state=4,
        )
        est.fit(design, d.label.astype(int), sample_weight=w)
        result[head] = export(est)
        np.testing.assert_allclose(
            model.evaluate(design[:4000], result[head]),
            est.predict_proba(design[:4000])[:, 1],
            atol=2e-14,
            rtol=0,
        )
    return result


def fit():
    d = get()
    e = ledger().sort_values(["project", "draw", "position"]).reset_index(drop=True)
    a = d[d.before >= 0].sort_values(["project", "draw", "before"])
    b = d[d.after >= 0].sort_values(["project", "draw", "after"])
    assert np.array_equal(e.before, a.label) and np.array_equal(e.after, b.label)
    assert len(d.project.unique()) == 31 and tuple(variants["support"]) == model.SUPPORT
    fit = dict(
        support=train_model(d, variants["support"]),
        ranking=train_model(d, variants["ranking"]),
        joint=dict(
            features=list(conditional.KEYS),
            pooled=fit_one(split(e)[1], outcome(e) + 1, e.project),
            heads=[getfit(e, k, 0.03) for k in ("full", "relative")],
        ),
        simplified=getfit(e, "score", 0.03),
    )
    print("training rows, proposals", len(d), len(e), flush=True)
    return fit


def save(fit, file):
    file.write_text(json.dumps(fit, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    save(fit(), WORK / "multirank.json")
