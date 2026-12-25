"""Held-out evaluation of a frozen selection-conditional calibrator."""

from concurrent.futures import ProcessPoolExecutor
from fit_calibration import OUT, pd, np
from datasets import TASKS, WORK, cohorts, refs, prev
from paircover import risk, calibration

I, J = risk.I, risk.J


def score(i):
    fit = calibration.load()
    model = risk.load()
    t, g, _, _, s, _, _ = TASKS[i]
    cohorts.PROCESSED = WORK
    x, y = (cohorts.read_cache(t, side) for side in ("src", "tgt"))
    bank = [r.loc[x.index].values for r in refs()]
    rng = np.random.default_rng(24012700 + i)
    draws = []
    exchanges = []
    for draw in range(20):
        a = x.values[:, rng.permutation(x.shape[1])[:20]]
        take = np.sort(np.argsort(-a.var(1), kind="stable")[:300])
        genes = x.index[take]
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        ev = risk.scores(
            a[take], [r[take] for r in bank], model["fixed_weight"], evaluator=prev.fast
        )
        ridge, adaptive, new, old, F, C = risk.describe(ev, keep)
        p = risk.predict(model["exchange"], F)
        original = risk.select(p)
        q, loc = calibration.revise(p, original, fit)
        pooled = calibration.transform(p[original], fit["pooled"])
        pick = original[loc]
        k = len(pick)
        raw = float(risk.predict(model["panel"], C[None, :])[0, 1]) if len(new) else 0.0
        adjusted = (
            calibration.transform([[1 - raw, raw]], fit["panel"])[0, 1]
            if len(new)
            else 0.0
        )
        row = dict(
            project=t,
            draw=draw,
            changes=len(new),
            raw_panel=raw,
            new_panel=adjusted,
            offers=len(original),
            retained=k,
            eligible=int(keep.sum()),
        )
        sets = {
            key: np.flatnonzero(keep)[
                np.argsort(-ev[0][key][keep], kind="stable")[:100]
            ]
            for key in risk.BASE
        }
        assert np.array_equal(sets["ridge"], ridge) and np.array_equal(
            sets["adaptive"], adaptive
        )
        for key, idx in [
            ("original", original),
            ("revised", pick),
            ("first_k", np.arange(k)),
            ("prefix", original[:k]),
            ("pooled", original[risk.select(pooled)]),
        ]:
            sets[key] = np.r_[ridge[~np.isin(ridge, old[idx])], new[idx]]
            assert len(np.unique(sets[key])) == 100 and keep[sets[key]].all()
        # The outcome is computed only after all lists and risks have been decided.
        r = np.abs(np.corrcoef(y.loc[genes[ok]].values))[np.triu_indices(ok.sum(), 1)]
        assert np.isfinite(r).all() and len(r) == keep.sum() >= 2000
        rank = np.flatnonzero(keep)[np.argsort(-r, kind="stable")]
        for denom, suffix in [(100, "_strict"), (20, "")]:
            truth = np.zeros(len(I), np.int8)
            truth[rank[: len(rank) // denom]] = 1
            for key, v in sets.items():
                row[key + suffix] = int(truth[v].sum())
            change = truth[new] - truth[old]
            row["uniform" + suffix] = row["ridge" + suffix] + (
                k * change.mean() if len(change) else 0.0
            )
            if suffix:
                strict = change
        row["harm"] = int((change < 0).sum())
        row["benefit"] = int((change > 0).sum())
        draws.append(row)
        table = pd.DataFrame(
            dict(
                project=t,
                draw=draw,
                position=original,
                change=change[original],
                strict=strict[original],
                retained=np.isin(original, pick),
            )
        )
        for name, v in [("raw", p[original]), ("selected", q), ("pooled", pooled)]:
            for j, label in enumerate(("loss", "tie", "gain")):
                table[name + "_" + label] = v[:, j]
        exchanges.append(table)
    return pd.DataFrame(draws), pd.concat(exchanges, ignore_index=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        a, b = zip(*pool.map(score, range(len(TASKS))))
    for name, values in [("draws", a), ("exchanges", b)]:
        pd.concat(values).to_csv(
            OUT / (name + ".csv"), index=False, float_format="%.17g"
        )
