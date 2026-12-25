"""Refit on historical data or evaluate a frozen model without updating it."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from common import ROOT, OUT, HIST, TEST, json, np, pd, response, digest
from prepare import CACHE, EXTRA, FINAL
from paircover.predict import coefficients, stack
from paircover.transfer import center_columns, unit
from paircover.consensus import normalize
from paircover.reliable import (
    NAMES,
    GRID,
    jackknife,
    alignment,
    features,
    comparisons,
    fit_experts,
    calibrate,
    predict_features,
    blend,
    concordance,
)

PACKAGE = ROOT.parent / "paircover"
DEPLOY = PACKAGE / "reliable.json"
SIZES = (10, 20, 30)
I, J = np.triu_indices(300, 1)
LEGACY = json.loads((PACKAGE / "weights.json").read_text())["weights"]["300"]
BANK = None


def panels(i, train):
    global BANK
    if BANK is None:
        BANK = [pd.read_pickle(CACHE / f"bank{j}") for j in range(10)]
    task, g, h, ns, nt = (HIST if train else TEST + EXTRA + FINAL)[i]
    src, tgt = (pd.read_pickle(CACHE / a) for a in (g, h))
    if h == "GSE3149":
        nt = 151
    if (src.shape[1], tgt.shape[1]) != (ns, nt):
        raise ValueError("Unexpected cohort size")
    genes = src.index.intersection(BANK[0].index).sort_values()
    x = src.loc[genes].values
    arrays = [r.loc[genes].values for r in BANK]
    rng = np.random.default_rng((20261220 if train else 202612200) + i)
    draws = [rng.permutation(ns) for _ in range(20)]
    for n in SIZES:
        for d, perm in enumerate(draws):
            sub = x[:, perm[:n]]
            take = np.sort(np.argsort(-sub.var(1), kind="stable")[:300])
            chosen = genes[take]
            mat = sub[take]
            q = stack(mat, [r[take] for r in arrays])
            se = jackknife(mat)
            support = chosen.isin(tgt.index)
            keep = support[I] & support[J]
            if keep.sum() < 2000:
                raise ValueError("Insufficient assayed pairs")
            y = response(tgt, chosen, support)
            yield task, n, d, mat.shape[1], q, se, keep, y


def top(x, k=100):
    return np.argsort(-x, kind="stable")[:k]


def training(arg):
    i, pilot = arg
    rows = {n: [] for n in SIZES}
    for task, n, d, actual, q, se, keep, y in panels(i, True):
        x = features(q, se)[keep]
        u = center_columns(x[:, :13])
        ridge = np.column_stack((u.T @ u, u.T @ y))
        diff = comparisons(x, y, 100000 * i + 100 * n + d, pilot)
        rows[n].append((ridge, diff))
    print("contrasts", task, flush=True)
    return {
        n: (np.mean([a for a, b in r], axis=0), np.vstack([b for a, b in r]))
        for n, r in rows.items()
    }


def heldout(arg):
    i, models, pilot = arg
    rows = []
    for task, n, d, actual, q, se, keep, y in panels(i, True):
        x = features(q, se)
        pred = predict_features(
            x,
            alignment(q[0], q[1:].mean(0)),
            models[n],
            1.0 if pilot else concordance(q[0], q[1:].mean(0)),
        )
        a, b = pred.scores["local"], pred.scores["alignment_only"]
        label = np.zeros(len(y), int)
        label[top(y, len(y) // 20)] = 1
        for alpha in GRID:
            hits = label[top(blend(a, b, alpha)[keep])].sum()
            if alpha == 0:
                control = hits
            rows.append(
                dict(
                    task=task,
                    n=n,
                    actual=actual,
                    draw=d,
                    alpha=alpha,
                    hits=hits,
                    gain=hits - control,
                )
            )
    print("held out", task, flush=True)
    return rows


def fit(pool, pilot):
    moments = list(pool.map(training, [(i, pilot) for i in range(len(HIST))]))

    def learn(exclude):
        out = {}
        for n in SIZES:
            stats, diffs = zip(*(m[n] for i, m in enumerate(moments) if i != exclude))
            model = fit_experts(np.vstack(diffs))
            ridge = coefficients([(s[:, :-1], s[:, -1]) for s in stats])
            out[n] = dict(**model, ridge=ridge.tolist(), multiplier=1.0)
        return out

    jobs = [(i, learn(i), pilot) for i in range(len(HIST))]
    df = pd.DataFrame([r for rows in pool.map(heldout, jobs) for r in rows])
    directory = OUT / "pilot" if pilot else OUT
    directory.mkdir(exist_ok=True)
    df.to_csv(directory / "calibration.csv", index=False, float_format="%.13g")
    models = learn(None)
    for n, model in models.items():
        table = df[df.n == n].pivot(
            index=["task", "draw"], columns="alpha", values="gain"
        )
        model["multiplier"] = calibrate(table[list(GRID)].to_numpy())
        print(n, model["multiplier"], flush=True)
    file = directory / "reliable.json"
    file.write_text(json.dumps(dict(features=NAMES, models=models), indent=2) + "\n")
    print("model", digest(file), flush=True)


def controls(q, x, model):
    layers = normalize(np.minimum(abs(q), 1.0) ** 1.5)[:, I, J]
    r = layers[1:].mean(0)
    raw = x[:, :13]
    return dict(
        source=layers[0],
        bank=r,
        fixed=layers[0] + r,
        legacy=raw @ LEGACY,
        ridge=raw @ model["ridge"],
    )


def evaluate(arg):
    i, pilot = arg
    file = ROOT / "results/pilot/reliable.json" if pilot else DEPLOY
    models = json.loads(file.read_text())["models"]
    group = (
        "replay"
        if i < len(TEST)
        else ("additional" if i < len(TEST + EXTRA) else "holdout")
    )
    if not pilot and (TEST + EXTRA + FINAL)[i][2] == "GSE3149":
        group = "sensitivity"
    rows = []
    for task, n, d, actual, original, se, keep, y in panels(i, False):
        model = models[str(n)]
        target = np.argsort(-y, kind="stable").argsort()
        for shift in [0, 150, 300] if n == 20 else [0]:
            q = original
            if shift:
                rng = np.random.default_rng(330000 + i * 1000 + d + shift)
                ix = np.arange(300)
                subset = rng.choice(300, shift, replace=False)
                ix[subset] = rng.permutation(subset)
                q = original.copy()
                q[1:] = original[1:, ix, :][:, :, ix]
            x = features(q, se)
            z = alignment(q[0], q[1:].mean(0))
            f = concordance(q[0], q[1:].mean(0))
            pred = predict_features(x, z, model, 1.0 if pilot else f)
            scores = {**controls(q, x, model), **pred.scores}
            ids = np.flatnonzero(keep)
            base = top(scores["local"][keep])
            entries = {
                name: (top(score[keep]), unit(score[keep]) @ y)
                for name, score in scores.items()
            }
            if not pilot:
                for cap in (10, 25, 50, 100):
                    name = f"cap{cap}"
                    selected = np.searchsorted(ids, pred.select(keep, cap))
                    entries[name] = (selected, np.nan)
            for method, (idx, corr) in entries.items():
                ranks = target[idx]
                changed = int(100 - np.isin(idx, base).sum())
                extra = (
                    {}
                    if pilot
                    else dict(concordance=f, agreement=pred.agreement, changed=changed)
                )
                rows.append(
                    dict(
                        group=group,
                        task=task,
                        n=n,
                        actual=actual,
                        draw=d,
                        shifted=shift,
                        pairs=len(y),
                        z=z,
                        guard_fraction=pred.fraction,
                        method=method,
                        hits=int((ranks < len(y) // 20).sum()),
                        strict=int((ranks < len(y) // 100).sum()),
                        correlation=corr,
                        **extra,
                    )
                )
    print("scored", group, task, flush=True)
    return rows


def summarize(df, pilot):
    keys = ["group", "n", "shifted", "method"]
    anchor = ["group", "task", "n", "shifted", "draw"]
    baseline = df[df.method == "local"][anchor + ["hits"]].rename(
        columns={"hits": "local_hits"}
    )
    v = df.merge(baseline, on=anchor, validate="many_to_one")
    v["delta"] = v.hits - v.local_hits
    v["loss"] = (-v.delta).clip(lower=0)
    v["decline"] = (v.delta < 0).astype(float)
    v["fallback"] = (v.guard_fraction == 0).astype(float)
    if not pilot:
        source = df[df.method == "source"][anchor + ["hits"]].rename(
            columns={"hits": "source_hits"}
        )
        v = v.merge(source, on=anchor, validate="many_to_one")
        v["source_loss"] = (v.source_hits - v.hits).clip(lower=0)
    cols = [
        "hits",
        "strict",
        "correlation",
        "delta",
        "loss",
        "decline",
        "fallback",
        "guard_fraction",
    ]
    if not pilot:
        cols += ["changed", "source_loss"]
    studies = v.groupby(keys + ["task", "actual"])[cols].mean().reset_index()
    directory = OUT / "pilot" if pilot else OUT
    directory.mkdir(exist_ok=True)
    studies.to_csv(directory / "studies.csv", index=False, float_format="%.13g")
    studies["negative"] = (studies.delta < 0).astype(int)
    groups = studies.groupby(keys)
    summary = groups[cols].mean()
    summary["negative"] = groups.negative.sum()
    summary["worst"] = groups.delta.min()
    summary["tasks"] = groups.size()
    summary.to_csv(directory / "summary.csv", float_format="%.13g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "evaluate"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.action == "fit":
            fit(pool, args.pilot)
        else:
            print(
                "locked",
                digest(ROOT / "results/pilot/reliable.json" if args.pilot else DEPLOY),
                flush=True,
            )
            count = len(TEST + EXTRA) + (0 if args.pilot else len(FINAL))
            jobs = [(i, args.pilot) for i in range(count)]
            df = pd.DataFrame([r for batch in pool.map(evaluate, jobs) for r in batch])
            directory = OUT / "pilot" if args.pilot else OUT
            directory.mkdir(exist_ok=True)
            df.to_csv(directory / "draws.csv", index=False, float_format="%.13g")
            summarize(df, args.pilot)
