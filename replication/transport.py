"""Evaluate GEO covers on untouched Xena TCGA matrices. No fitting to any target values."""

from core import (
    Path,
    np,
    pd,
    OUT,
    ORGS,
    STUDIES,
    groups,
    absolute,
    normalized,
    freeze,
    old,
    masks,
    shared,
    source,
    objective,
    summaries,
)
from rivals import rewire
from prepare import tcga
from itertools import permutations
import sys


def norm(x):
    return (
        normalized(x.astype(float))
        if x.any() and not x.all()
        else np.full(len(x), np.nan)
    )


def families(n):
    return {
        **groups(n),
        **(
            dict(
                bestNMF=["NMF_one", "NMF_0.5", "NMF_0.8", "NMF_budget"],
                bestLeiden=["Leiden_0.5", "Leiden_1", "Leiden_2"],
                bestKME=["kME_0.5", "kME_0.7"],
            )
            if n == 300
            else {}
        ),
    }


def run(w, t):
    freeze()
    frozen = old()
    summaries_all = []
    score_rows = []
    best_rows = []
    nulls = []
    rewire_scores = []
    unc = []
    sens = []
    attr = []
    specific = []
    cache = {key: tcga(t / (key + ".gz"), key)[0] for key in STUDIES.values()}
    rng = np.random.default_rng(82818)
    for n in [300, 1000]:
        batch = []
        ci = {}
        for gi, g in enumerate(ORGS):
            genes, _ = source(w, g, n)
            m = masks(frozen, g, n, genes)
            if n == 300:
                with np.load(t / f"{g}_controls.npz") as f:
                    m.update(dict(f))
            with np.load(t / f"{g}_{n}.npz") as z:
                y = z["y"]
                ix = z["ix"]
                primary = z["primary"]
                np.testing.assert_array_equal(z["genes"], genes[ix])
            truth = absolute(y)
            ij = np.triu_indices(len(y), 1)
            targets = normalized(truth[ij])
            model = {k: h[ix] for k, h in m.items()}
            u = {k: norm(shared(h)[ij]) for k, h in model.items()}
            row = {k: float(a @ targets) for k, a in u.items()}
            for k, h in model.items():
                np.testing.assert_allclose(
                    row[k], objective(truth, h), atol=1e-10, equal_nan=True
                )
                score_rows.append(
                    dict(
                        organ=g,
                        target=STUDIES[g],
                        size=n,
                        method=k,
                        score=row[k],
                        mapped=len(y),
                        nonempty=h.any(0).sum(),
                        covered=shared(h).any(1).sum(),
                        dual=(h.sum(1) > 1).sum(),
                    )
                )
            if n == 300:
                # Sample target columns jointly across the fixed masks. No target refit in this endpoint.
                keys = list(u)
                matrix = np.stack(list(u.values()))
                draws = np.stack(
                    [
                        matrix
                        @ normalized(
                            absolute(y[:, rng.integers(0, y.shape[1], y.shape[1])])[ij]
                        )
                        for _ in range(500)
                    ]
                )
                boot = {k: v for k, v in zip(keys, draws.T)}
            for k, ids in families(n).items():
                valid = [name for name in ids if np.isfinite(row[name])]
                chosen = max(valid, key=row.get) if valid else None
                row[k] = row[chosen] if chosen else np.nan
                best_rows.append(
                    dict(
                        organ=g,
                        size=n,
                        method=k,
                        actual=chosen,
                        valid=len(valid),
                        total=len(ids),
                        score=row[k],
                    )
                )
                if n == 300:
                    boot[k] = (
                        np.stack([boot[v] for v in valid]).max(0)
                        if valid
                        else np.full(500, np.nan)
                    )
            batch.append(row)
            if g == "melanoma":
                for label, which in [("primary", primary), ("metastatic", ~primary)]:
                    if which.sum() >= 20:
                        tv = normalized(absolute(y[:, which])[ij])
                        for k, v in u.items():
                            sens.append(
                                dict(
                                    size=n,
                                    subtype=label,
                                    participants=which.sum(),
                                    method=k,
                                    score=v @ tv,
                                )
                            )
            if n == 300:
                for k in [
                    "Hard",
                    "Mean",
                    "MeanMulti",
                    "best3",
                    "bestAll",
                    "bestLeiden",
                    "bestNMF",
                    "bestKME",
                    "Pruned",
                    "Seed",
                ]:
                    gap = boot["Learn"] - boot[k]
                    ci.setdefault(k, []).append(gap)
                    unc.append((g, k, *np.quantile(gap, [0.025, 0.975])))
                # Randomize the positions of second assignments only, before applying the mapping mask.
                values = []
                for j, (hr, accept, changed) in enumerate(
                    rewire(m["Learn"], m["Pruned"], 42157 + gi)
                ):
                    v = norm(shared(hr[ix])[ij]) @ targets
                    nulls.append((g, j, v, accept, changed))
                    values.append(v)
                rewire_scores.append(
                    dict(
                        organ=g,
                        learn=row["Learn"],
                        pruned=row["Pruned"],
                        rewired=np.mean(values),
                        lo=np.quantile(values, 0.025),
                        hi=np.quantile(values, 0.975),
                        delta=row["Learn"] - np.mean(values),
                        pruned_delta=row["Learn"] - row["Pruned"],
                        at_least_observed=int(
                            (np.asarray(values) >= row["Learn"]).sum()
                        ),
                    )
                )
                attr.append(
                    dict(
                        organ=g,
                        hard=row["Hard"],
                        continued=row["Continue"],
                        release=row["Release"],
                        release_delta=row["Release"] - row["Continue"],
                        learn_delta=row["Learn"] - row["Hard"],
                    )
                )
                common = np.logical_and.reduce(
                    [np.isin(genes, df.index) for df in cache.values()]
                )
                for key, df in cache.items():
                    q = absolute(df.loc[genes[common]].to_numpy())
                    for label in ["Learn", "Mean", "Hard", "Seed", "signed"]:
                        specific.append(
                            dict(
                                organ=g,
                                method=label,
                                genes=common.sum(),
                                target=key,
                                score=objective(q, m[label][common]),
                            )
                        )
            print("transport", n, g, round(row["Learn"], 4), flush=True)
        frame = pd.DataFrame(batch, index=ORGS).rename_axis("organ")
        frame.to_csv(OUT / f"transfer_{n}.csv")
        for k, arr in ci.items():
            unc.append(
                ("macro6", k, *np.quantile(np.mean(arr, axis=0), [0.025, 0.975]))
            )
        summaries_all.extend(
            summaries(frame, [k for k in frame.columns if k != "Learn"], n)
        )
    pd.DataFrame(summaries_all).to_csv(OUT / "transfer_summary.csv", index=False)
    pd.DataFrame(score_rows).to_csv(OUT / "transport.csv", index=False)
    pd.DataFrame(best_rows).to_csv(OUT / "families.csv", index=False)
    pd.DataFrame(unc, columns=["organ", "comparison", "lo", "hi"]).to_csv(
        OUT / "conditional.csv", index=False
    )
    pd.DataFrame(
        nulls, columns=["organ", "draw", "score", "acceptance", "changed"]
    ).to_csv(OUT / "swaps.csv", index=False)
    pd.DataFrame(rewire_scores).to_csv(OUT / "rewired.csv", index=False)
    pd.DataFrame(attr).to_csv(OUT / "release.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "melanoma.csv", index=False)
    frame = pd.DataFrame(specific)
    frame.to_csv(OUT / "specificity.csv", index=False)
    matches = []
    for name, sl in frame.groupby("method"):
        a = (
            sl.pivot(index="organ", columns="target", values="score")
            .loc[ORGS, list(STUDIES.values())]
            .to_numpy()
        )
        v = np.array([a[np.arange(6), list(p)].mean() for p in permutations(range(6))])
        diag = a.diagonal()
        rest = (a.sum(1) - diag) / 5
        matches.append(
            dict(
                method=name,
                matched=diag.mean(),
                mismatched=rest.mean(),
                delta=(diag - rest).mean(),
                wins=int((diag > rest).sum()),
                n_assignments=len(v),
                as_good=int((v >= v[0] - 1e-12).sum())
                if np.isfinite(v).all()
                else np.nan,
            )
        )
    pd.DataFrame(matches).to_csv(OUT / "match_summary.csv", index=False)
    print(pd.DataFrame(matches).round(4))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
