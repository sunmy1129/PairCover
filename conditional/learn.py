"""Models for head-to-head, project-balanced forecasting and retrieval."""

from collect import *
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from fit_calibration import fit_one
from paircover.calibration import transform


def fit(z, y, groups, ridge):
    # z is the state-specific design (n exchanges, four outcomes, d features)
    _, g, c = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / (len(c) * c[g])
    y = np.eye(z.shape[1])[y]

    def likelihood(beta):
        eta = z @ beta
        value = w @ (logsumexp(eta, axis=1) - (eta * y).sum(1)) + ridge / 2 * (
            beta @ beta
        )
        grad = np.einsum("ijk,ij,i->k", z, softmax(eta, axis=1) - y, w) + ridge * beta
        return value, grad

    res = minimize(
        likelihood,
        np.zeros(z.shape[2]),
        method="L-BFGS-B",
        jac=True,
        options=dict(gtol=1e-7, ftol=1e-12, maxiter=300),
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def getfit(df, kind, lam):
    p = df[["loss", "tie", "gain"]].to_numpy()
    y = (2 * df.before + df.after).to_numpy(int)
    v = model.features(df[list(model.KEYS)].to_numpy(), p, kind)
    _, g, c = np.unique(df.project, return_counts=True, return_inverse=True)
    w = 1 / (len(c) * c[g])
    center = w @ v
    scale = np.maximum(np.sqrt(w @ ((v - center) ** 2)), 1e-7)
    f = dict(kind=kind, center=center.tolist(), scale=scale.tolist(), penalty=lam)
    z = model.design(v, f)
    f["coef"] = fit(z, y, df.project, lam).tolist()
    return f


def split(df):
    return df[list(model.KEYS)].values, df[["loss", "tie", "gain"]].values


def outcome(df):
    return (df.after - df.before).values


def cross(test):
    projects = sorted(test.project.unique())
    res = []
    for k in range(7):
        mask = test.project.isin(projects[k::7])
        tr = test[~mask]
        te = test[mask]
        F, P = split(te)
        b = fit_one(split(tr)[1], outcome(tr) + 1, tr.project)
        out = te[["project", "draw", "position", "before", "after", "original"]].copy()

        def record(name, q):
            for j, c in [(0, "_l"), (2, "_g")]:
                out[name + c] = q[:, j]

        record("pooled", transform(P, [b]))
        record("raw", P)
        for kind in [
            "score",
            "bank",
            "both",
            "full",
            "relative",
            "tree",
            "joint",
            "context",
        ]:
            for lam in [0.03, 0.3, 1.0]:
                fit = getfit(tr, kind, lam)
                record(kind + str(lam), model.predict(F, P, fit))
        res.append(out)
        print("fold", k, flush=True)
    return pd.concat(res, ignore_index=True)


def explore():
    d = pd.read_csv(OUT / "dev_exchanges.csv.gz")
    cv = cross(d)
    cv.to_csv(WORK / "cv.csv", index=False)
    rows = []
    for name in [k[:-2] for k in cv if k.endswith("_l")]:
        q = cv[[name + "_l", name + "_g"]].values
        change = outcome(cv)
        score = cv[["project", "draw"]].copy()
        score["Brier"] = (q[:, 0] - (change < 0)) ** 2
        score["pre"] = q[:, 0]
        score["net"] = q[:, 1] - q[:, 0]
        score["change"] = change
        score["orig"] = cv.original
        b = score.groupby("project").Brier.mean()
        a = score[score.orig == 1].groupby("project").Brier.mean()
        panel = []
        for (project, draw), part in score.groupby(["project", "draw"]):
            p = q[part.index]
            ix = risk.select(np.c_[p[:, 0], 1 - p.sum(1), p[:, 1]])
            v = part.change.values[ix].sum()
            panel.append(dict(project=project, hits=v, shortfall=max(0, -v), K=len(ix)))
        if name == "pooled":
            base = b
        rows.append(
            dict(
                method=name,
                Brier=b.mean(),
                old=a.mean(),
                better=(b < base).sum(),
                **pd.DataFrame(panel).groupby("project").mean().mean(),
            )
        )
    print(pd.DataFrame(rows).sort_values("Brier").round(5).to_string(index=False))


def direct_design(v):
    # Direct logits for loss and gain with the same covariates. Tie is the reference.
    x = np.column_stack([np.full(len(v), 4.0), v])
    return np.concatenate(
        [
            x[:, None, :] * np.array([1, 0, 0])[None, :, None],
            x[:, None, :] * np.array([0, 0, 1])[None, :, None],
        ],
        axis=2,
    )


def direct(df, kind):
    f, p = split(df)
    h = getfit(df, kind, 0.03)
    z = np.clip((model.features(f, p, kind) - h["center"]) / h["scale"], -4, 4)
    h["coef"] = fit(direct_design(z), outcome(df) + 1, df.project, 0.03).tolist()
    return h


def train(df):
    # No study from the validation batch contributes to these parameters.
    assert df.project.nunique() == 21
    pooled = fit_one(split(df)[1], outcome(df) + 1, df.project)
    return dict(
        features=list(model.KEYS),
        training=sorted(df.project.unique()),
        pooled=pooled,
        heads=[getfit(df, k, 0.03) for k in ["relative", "full"]],
    )


def controls(df):
    return dict(
        direct=[direct(df, k) for k in ["relative", "full"]],
        scores=getfit(df, "score", 0.03),
    )


def ablate(f, p, base, modelset):
    prob = []
    for h in modelset["direct"]:
        z = np.clip((model.features(f, p, h["kind"]) - h["center"]) / h["scale"], -4, 4)
        prob.append(softmax(direct_design(z) @ h["coef"], axis=1))
    return dict(
        direct=0.25 * base + 0.75 * np.mean(prob, axis=0),
        scores=0.25 * base + 0.75 * model.predict(f, p, modelset["scores"]),
    )


if __name__ == "__main__":
    import json

    if "--explore" in sys.argv:
        explore()
    else:
        df = pd.read_csv(OUT / "dev_exchanges.csv.gz")
        for path, obj in [
            (ROOT / "paircover/conditional.json", train(df)),
            (HERE / "controls.json", controls(df)),
        ]:
            path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
