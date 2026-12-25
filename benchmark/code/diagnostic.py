"""Exploratory controls for model attribution, excluded from the primary analysis."""

from concurrent.futures import ProcessPoolExecutor
from common import TEST, np, pd, json, save
from run import (
    panels,
    DEPLOY,
    EXTRA,
    FINAL,
    controls,
    top,
    features,
    alignment,
    concordance,
    predict_features,
    unit,
    blend,
)
from paircover.reliable import shortlist, weight
import run


def compare(i):
    run.SIZES = (20,)
    model = json.loads(DEPLOY.read_text())["models"]["20"]
    rows = []
    for task, n, d, actual, original, se, keep, y in panels(i, False):
        group = (
            "replay"
            if i < 8
            else "additional"
            if i < 11
            else "sensitivity"
            if task == "ovarian"
            else "holdout"
        )
        target = np.argsort(-y, kind="stable").argsort()
        for shift in [0, 150, 300]:
            q = original.copy()
            if shift:
                rng = np.random.default_rng(330000 + i * 1000 + d + shift)
                ix = np.arange(300)
                subset = rng.choice(300, shift, replace=False)
                ix[subset] = rng.permutation(subset)
                q[1:] = original[1:, ix, :][:, :, ix]
            x = features(q, se)
            mean = q[1:].mean(0)
            z = alignment(q[0], mean)
            pred = predict_features(x, z, model, concordance(q[0], mean))
            s = pred.scores
            a = model["multiplier"]
            local = s["local"][keep]
            h = lambda ids: int((target[ids] < len(y) // 20).sum())
            baseline = h(top(local))
            variants = {
                "constant": (blend(s["local"], s["transfer"], a), 1.0),
                "global": (blend(s["local"], s["transfer"], a * weight(z)), weight(z)),
                "full": (s["guarded"], pred.agreement),
            }
            old = controls(q, x, model)
            for name, score in [
                ("fixed", old["fixed"]),
                ("plain", s["plain"]),
                ("ridge", old["ridge"]),
                ("legacy", old["legacy"]),
            ]:
                variants["guard_" + name] = (
                    blend(s["local"], unit(score), pred.fraction),
                    pred.agreement,
                )
            for method, (score, g) in variants.items():
                selected = shortlist(local, score[keep], 100, int(50 * g))
                hits = h(selected)
                rows.append(
                    dict(
                        group=group,
                        task=task,
                        draw=d,
                        shifted=shift,
                        method=method,
                        hits=hits,
                        delta=hits - baseline,
                        loss=max(baseline - hits, 0),
                    )
                )
    print(task, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        df = pd.DataFrame(
            [
                r
                for rows in pool.map(compare, range(len(TEST + EXTRA + FINAL)))
                for r in rows
            ]
        )
    save(df, "diagnostic_draws")
    save(
        df.groupby(["group", "shifted", "method"])[["hits", "delta", "loss"]]
        .mean()
        .reset_index(),
        "diagnostic",
    )
