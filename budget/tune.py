"""Fit quota-specific preferences with cross-fitted historical probabilities only."""

from history_data import *
from train_budget import oof
from itertools import product


def arrays(d, prob):
    batches = list(d.groupby("group").indices.values())
    idx = np.zeros((len(batches), max(map(len, batches))), int)
    valid = np.zeros_like(idx, bool)
    for j, b in enumerate(batches):
        idx[j, : len(b)] = b
        valid[j, : len(b)] = True
    r = d.ridge.values[idx]
    c = d.constant.values[idx]
    hits = d.label.values[idx]
    strict = (d["rank"] <= d.eligible // 100).values[idx]
    q = prob.mean(1)[idx]
    spread = np.abs(prob[:, 0] - prob[:, 1])[idx] / 2

    def z(x):
        v = np.where(valid, x, np.nan)
        scale = np.nanstd(v, axis=1, ddof=1, keepdims=True).clip(0.01)
        return (x - np.nanmean(v, axis=1, keepdims=True)) / scale, scale

    def pos(x):
        order = np.argsort(-np.where(valid, x, -np.inf), axis=1, kind="stable")
        return np.argsort(order, axis=1) < 100

    ridge = pos(r)
    fixed = pos(c)
    k = (fixed & ~ridge).sum(1)
    score, sd = z(q)
    uncertainty = spread / sd * np.where(fixed, 1.0, -1.0)
    return dict(
        r=ridge,
        f=fixed,
        C=z(c)[0],
        Q=score,
        D=uncertainty,
        y=hits,
        y1=strict,
        k=k,
        valid=valid,
        projects=d.project.values[idx[:, 0]],
    )


def grid(a, params):
    keep = a["r"]
    take = a["k"]
    y = a["y"]
    y1 = a["y1"]
    outputs = []
    for group, n in [(keep, 100 - take), (~keep, take)]:
        valid = a["valid"] & group
        h = []
        for alpha, radius in params:
            score = (1 - alpha) * (a["Q"] + radius * a["D"]) + alpha * a["C"]
            ix = np.argsort(-np.where(valid, score, -np.inf), axis=1, kind="stable")[
                :, :100
            ]
            use = np.arange(100)[None, :] < n[:, None]
            h.append(
                np.stack(
                    [
                        (np.take_along_axis(v, ix, axis=1) * use).sum(1)
                        for v in [y, y1, ~a["f"]]
                    ],
                    axis=1,
                )
            )
        outputs.append(np.array(h, dtype=float))
    return outputs


def diagnose(a, params, output):
    base = (a["r"] * a["y"]).sum(1)
    fixed = (a["f"] * a["y"]).sum(1)
    rows = []
    utility = []
    for i, (keep, take) in enumerate(product(range(len(params)), repeat=2)):
        if params[keep][1] != params[take][1]:
            continue
        h, strict, changes = (output[0][keep] + output[1][take]).T
        sf = np.maximum(base - h, 0)
        g = (h - fixed).reshape(-1, 20).mean(1)
        rows.append(
            [
                params[keep][0],
                params[take][0],
                params[keep][1],
                h.mean(),
                strict.mean(),
                sf.mean(),
                (h < base).mean(),
                changes.mean(),
                (g > 0).sum(),
                (g < 0).sum(),
                g.min(),
                (h - sf).mean(),
            ]
        )
        utility.append((h - sf).reshape(-1, 20).mean(1))
    res = pd.DataFrame(
        rows,
        columns="retain recruit radius hits strict shortfall below revise more fewer worst utility".split(),
    )
    return res, np.array(utility)


def run():
    d = historical()
    a = arrays(d, oof(d))
    print("K", a["k"].mean(), (a["k"] == 0).sum(), flush=True)
    params = list(
        product(
            [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1], [0, 0.25, 0.5, 1, 2]
        )
    )
    output = grid(a, params)
    df, utility = diagnose(a, params, output)
    from paircover.budget import WEIGHTS

    best = df.loc[df.utility.idxmax()]
    np.testing.assert_array_equal(
        best[["retain", "recruit", "radius"]].to_numpy(), WEIGHTS
    )
    df.to_csv(WORK / "search.csv", index=False)
    np.save(WORK / "utility.npy", utility)
    print(
        df.sort_values("utility", ascending=False)
        .head(12)
        .round(4)
        .to_string(index=False)
    )
    print(df.query("retain==recruit and radius==0").round(4).to_string(index=False))


if __name__ == "__main__":
    run()
