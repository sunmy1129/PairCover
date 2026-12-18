"""Compute external outcomes only after saving all fixed covers."""

import sys, itertools
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from paircover import objective, shared
from paircover.predict import normalized
from train import load, path
from data import out, spec

orig = ["signed", "unsigned", "bicor"]


def groups(n):
    pooled = ["pooled_" + s for s in orig]
    eq = ["equal_" + s for s in orig]
    con = ["consensus_signed", "consensus_unsigned"]
    extra = (
        ["signed_min5", "unsigned_min5", "signed_p6", "unsigned_p12"]
        if n == 300
        else []
    )
    return dict(
        best3=orig,
        bestSource=orig + extra,
        bestPooled=pooled,
        bestEqual=eq,
        bestConsensus=con,
        bestAll=orig + extra + pooled + eq + con,
    )


def absolute(y):
    z = y - y.mean(axis=1, keepdims=True)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-15)
    return np.abs(z @ z.T)


def difference(a, b, q):
    keep = shared(a).any(1) & shared(b).any(1)
    gap = objective(q, b) - objective(q, a)
    grouping = objective(q, b & keep[:, None]) - objective(q, a & keep[:, None])
    joint = q[np.ix_(keep, keep)]
    common = (
        objective(joint, b[keep]) - objective(joint, a[keep])
        if len(joint) > 2
        else np.nan
    )
    return dict(
        delta=gap,
        grouping=grouping,
        coverage_change=gap - grouping,
        common_delta=common,
        common_genes=keep.sum(),
    )


def signflip(v):
    if not np.isfinite(v).all():
        return np.nan
    return np.mean(
        np.abs(np.asarray(list(itertools.product([-1, 1], repeat=len(v)))) @ v)
        >= abs(v.sum()) - 1e-12
    )


def main(w):
    results = []
    contrasts = []
    assignments = []
    curves = []
    intervals = []
    boot = defaultdict(list)
    for n in [300, 1000]:
        for i, (g, s, t, ns, nt) in enumerate(spec["pairs"]):
            meta = dict(organ=g, size=n, source=s, target=t, both_new=i < 4)
            root = path(w, g, n)
            curves.append(pd.read_csv(root.with_suffix(".trace.csv")))
            with np.load(root.with_suffix(".npz")) as d:
                genes = d["genes"]
            with np.load(root.with_suffix(".target.npz")) as d:
                ix = d["ix"]
                y = d["y"]
            models = load(w, g, n)
            sliced = {k: m[ix] for k, m in models.items()}
            idx = np.triu_indices(len(y), 1)
            truth = absolute(y)
            u = truth[idx]
            top = np.argsort(-u, kind="stable")[: int(np.ceil(len(u) * 0.05))]
            metrics = {}
            base = {}
            for k, m in models.items():
                z = shared(sliced[k])
                v = z[idx]
                score = objective(truth, sliced[k])
                metrics[k] = score
                if n == 300 and np.isfinite(score):
                    base[k] = normalized(v.astype(float))
                results.append(
                    dict(
                        **meta,
                        method=k,
                        score=score,
                        modules=m.shape[1],
                        n_mapped=ix.sum(),
                        coverage=z.any(1).mean(),
                        overlap=(m.sum(1) > 1).mean(),
                        density=v.mean(),
                        f1=2 * v[top].sum() / (len(top) + v.sum())
                        if np.isfinite(score)
                        else np.nan,
                    )
                )
                assignments.extend(
                    (
                        g,
                        n,
                        k,
                        gene,
                        int(on),
                        "|".join(str(j + 1) for j in np.flatnonzero(row)),
                    )
                    for gene, on, row in zip(genes, ix, m, strict=True)
                )
            if n == 300:
                rng = np.random.default_rng(27997 + i)
                keys = list(base)
                matrix = np.stack(list(base.values()))
                draws = np.stack(
                    [
                        matrix
                        @ normalized(
                            absolute(y[:, rng.integers(0, len(y.T), len(y.T))])[idx]
                        )
                        for b in range(1000)
                    ]
                )
            for name, variants in {
                **{k: [k] for k in models if k != "Learn"},
                **groups(n),
            }.items():
                ok = [k for k in variants if np.isfinite(metrics[k])]
                j = max(ok, key=metrics.get) if ok else None
                gap = (
                    difference(sliced[j], sliced["Learn"], truth)
                    if j
                    else dict(delta=np.nan)
                )
                contrasts.append(
                    dict(
                        **meta,
                        comparison=name,
                        actual=j,
                        defined=len(ok),
                        total=len(variants),
                        score=metrics["Learn"],
                        baseline=metrics.get(j, np.nan),
                        **gap,
                    )
                )
                if n == 300 and ok:
                    v = draws[:, keys.index("Learn")] - draws[
                        :, [keys.index(k) for k in ok]
                    ].max(1)
                    boot[name].append(v)
                    intervals.append((g, name, *np.quantile(v, [0.025, 0.975])))
            print(n, g, round(metrics["Learn"], 5), flush=True)
    for name, draws in boot.items():
        if len(draws) == 6:
            intervals.append(
                ("macro6", name, *np.quantile(np.mean(draws, 0), [0.025, 0.975]))
            )
    d = pd.DataFrame(contrasts)
    d.to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(results).to_csv(out / "scores.csv", index=False)
    pd.concat(curves).to_csv(out / "traces.csv", index=False)
    pd.DataFrame(intervals, columns=["organ", "comparison", "lo", "hi"]).to_csv(
        out / "intervals.csv", index=False
    )
    pd.DataFrame(
        assignments, columns=["organ", "size", "method", "gene", "mapped", "modules"]
    ).to_csv(
        out / "memberships.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0),
    )
    summary = []
    for (n, k), data in d.groupby(["size", "comparison"]):
        v = data.delta.to_numpy()
        complete = (data.defined == data.total).all() and np.isfinite(v).all()
        mean4 = data.delta[data.both_new].to_numpy().mean()
        summary.append(
            dict(
                size=n,
                comparison=k,
                learn=data.score.mean(),
                baseline=data.baseline.to_numpy().mean(),
                delta=v.mean(),
                wins=(v > 1e-12).sum(),
                mean4=mean4,
                wins4=(data.delta[data.both_new] > 1e-12).sum(),
                worst_loo=((v.sum() - v) / 5).min(),
                sign_flip_p=signflip(v),
                complete=complete,
                gate=bool(
                    complete and (v > 1e-12).sum() >= 4 and v.mean() > 0 and mean4 > 0
                ),
            )
        )
    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    print(
        s[
            s.comparison.isin(
                ["Mean", "MeanMulti", "Two", "best3", "bestAll", "Hard", "Contrast"]
            )
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
