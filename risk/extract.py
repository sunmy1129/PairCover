"""Replay public rc2 panels. Keep expression arrays and sample identifiers private."""

import sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "confirmation"))
from locked import PROJECTS, WORK, CROSS, OUT, verify_lock, refs, pd, np
from extension import ALL
from develop import fast
from paircover.risk import I, J, BASE, EXCHANGE, PANEL, scores, describe
import cohorts

CACHE = Path(os.environ.get("RISK_WORK", HERE / "work"))
CACHE.mkdir(exist_ok=True, parents=True)
TASKS = [(x[1], x[2], "older") for x in ALL] + [(x[0], x[1], "later") for x in PROJECTS]
assert (
    len(set(x[0] for x in TASKS)) == len(set(x[1] for x in TASKS)) == len(TASKS) == 28
)


def replay(i):
    t, geo, group = TASKS[i]
    if group == "later":
        cohorts.PROCESSED = WORK / "ready"
        prior = pd.read_csv(OUT / "draws.csv")
    else:
        cohorts.PROCESSED = cohorts.WORK / "processed"
        prior = pd.read_csv(CROSS / "results/extra_draws.csv").replace(
            {"method": {"rank": "unprotected"}}
        )
    prior = prior[prior.project == t].set_index(["draw", "method"])
    static = pd.read_csv(CROSS / "results/stability_dev.csv").reliability.mean()
    x, y = (cohorts.read_cache(t, side) for side in ("src", "tgt"))
    assert x.index.is_monotonic_increasing
    bank = [r.loc[x.index].values for r in refs()]
    rng = np.random.default_rng(9906270 + i)
    panels = []
    swaps = []
    for draw in range(100 if group == "later" else 20):
        a = x.values[:, rng.permutation(x.shape[1])[:20]]
        take = np.sort(np.argsort(-a.var(1), kind="stable")[:300])
        genes = x.index[take]
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        mat = a[take]
        bs = [r[take] for r in bank]
        ev = scores(mat, bs, static, evaluator=fast)
        rid, ad, enter, leave, F, c = describe(ev, keep)
        # Ground truth is attached after constructing all features and candidate matches.
        val = abs(np.corrcoef(y.loc[genes[ok]].values))[np.triu_indices(ok.sum(), 1)]
        assert np.isfinite(val).all() and keep.sum() == len(val)
        order = np.flatnonzero(keep)[np.argsort(-val, kind="stable")]
        truth = np.zeros(len(I), np.int8)
        truth[order[: len(order) // 20]] = 1
        strict = np.zeros_like(truth)
        strict[order[: len(order) // 100]] = 1
        row = dict(
            project=t,
            series=geo,
            group=group,
            draw=draw,
            **dict(zip(PANEL, c, strict=True)),
        )
        for name in BASE:
            idx = np.flatnonzero(keep)[
                np.argsort(-ev[0][name][keep], kind="stable")[:100]
            ]
            row[name] = int(truth[idx].sum())
            row[name + "_strict"] = int(strict[idx].sum())
            assert row[name] == prior.loc[(draw, name), "hits"], (
                t,
                draw,
                name,
                row[name],
            )
            assert row[name + "_strict"] == prior.loc[(draw, name), "strict"]
        assert sum(truth[enter] - truth[leave]) == row["adaptive"] - row["ridge"]
        panels.append(row)
        block = pd.DataFrame(F, columns=EXCHANGE)
        block["project"] = t
        block["draw"] = draw
        block["swap"] = np.arange(len(F))
        block["change"] = truth[enter] - truth[leave]
        block["strict_change"] = strict[enter] - strict[leave]
        swaps.append(block)
    pd.DataFrame(panels).to_csv(
        CACHE / (t + "_panels.csv"), index=False, float_format="%.12g"
    )
    pd.concat(swaps).drop(columns=list(PANEL)).to_csv(
        CACHE / (t + "_swaps.csv.gz"), index=False, float_format="%.9g"
    )
    print(t, len(panels), flush=True)


if __name__ == "__main__":
    verify_lock()
    if "--merge" not in sys.argv:
        ids = [
            i for i, (t, *_) in enumerate(TASKS) if len(sys.argv) == 1 or t in sys.argv
        ]
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(pool.map(replay, ids))
    if len(sys.argv) == 1 or "--merge" in sys.argv:
        for suffix in ["panels.csv", "swaps.csv.gz"]:
            dest = HERE / "results" / suffix
            with dest.open("wb") as f:
                import gzip

                stream = (
                    gzip.GzipFile(fileobj=f, mode="wb", mtime=0)
                    if suffix.endswith("gz")
                    else f
                )
                for i, (t, *_) in enumerate(TASKS):
                    p = CACHE / (t + "_" + suffix)
                    with (
                        gzip.open(p, "rb") if suffix.endswith("gz") else p.open("rb")
                    ) as src:
                        if i:
                            src.readline()
                        stream.write(src.read())
                if stream is not f:
                    stream.close()
