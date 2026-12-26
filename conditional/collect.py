"""Rebuild development panels, or evaluate the frozen model on new studies."""

import sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "calibrated")]
import datasets as history
from datasets import pd, np, refs, cohorts, prev
from paircover import conditional as model, risk

WORK = Path(os.environ.get("COND_WORK", HERE / "work"))
OUT = Path(os.environ.get("COND_OUT", HERE / "results"))
I, J = risk.I, risk.J
OUT.mkdir(exist_ok=True, parents=True)


def data(test=False):
    if test:
        from studies import TASKS

        return [(t, WORK, 26122500 + i) for i, (t, *_) in enumerate(TASKS)]
    return (
        [
            (t, history.OLD / "ready", 9906288 + i)
            for i, (t, *_) in enumerate(prev.PROJECTS)
        ]
        + [(t, prev.CACHE, 9906298 + i) for i, (t, *_) in enumerate(prev.TASKS)]
        + [(t, history.WORK, 24012700 + i) for i, (t, *_) in enumerate(history.TASKS)]
    )


def collect(task):
    t, path, seed = task
    fit = risk.load()
    cohorts.PROCESSED = path
    x, y = (cohorts.read_cache(t, side) for side in ("src", "tgt"))
    bank = [r.loc[x.index].values for r in refs()]
    rng = np.random.default_rng(seed)
    rows = []
    panels = []
    for draw in range(20):
        a = x.values[:, rng.permutation(x.shape[1])[:20]]
        take = np.sort(np.argsort(-a.var(1), kind="stable")[:300])
        genes = x.index[take]
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        r, ad, new, old, p, f, s = model.describe(
            a[take], [b[take] for b in bank], keep, fit, prev.fast
        )
        frame = pd.DataFrame(f, columns=model.KEYS)
        frame[["loss", "tie", "gain"]] = p
        frame["project"] = t
        frame["draw"] = draw
        frame["position"] = np.arange(len(new))
        frame["original"] = np.isin(frame.position, risk.select(p)).astype(int)
        row = dict(project=t, draw=draw, proposals=len(new), eligible=keep.sum())
        # Only the labels below use external expression values.
        values = np.abs(np.corrcoef(y.loc[genes[ok]].values))[
            np.triu_indices(sum(ok), 1)
        ]
        assert len(values) == keep.sum() >= 2000 and np.isfinite(values).all()
        rank = np.flatnonzero(keep)[np.argsort(-values, kind="stable")]
        for d, suffix in [(20, ""), (100, "_strict")]:
            truth = np.zeros(len(I), np.int8)
            truth[rank[: len(rank) // d]] = 1
            frame["before" + suffix] = truth[old]
            frame["after" + suffix] = truth[new]
            for k in risk.BASE:
                ids = np.flatnonzero(keep)[np.argsort(-s[k][keep], kind="stable")[:100]]
                row[k + suffix] = int(truth[ids].sum())
        rows.append(frame)
        panels.append(row)
    print(t, len(panels), flush=True)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(panels)


def main():
    test = "--test" in sys.argv
    tag = "test" if test else "dev"
    with ProcessPoolExecutor(max_workers=int(os.getenv("COND_JOBS", "5"))) as pool:
        tables = zip(*pool.map(collect, data(test)))
        for name, blocks in zip(("exchanges", "panels"), tables):
            pd.concat(blocks, ignore_index=True).to_csv(
                OUT / f"{tag}_{name}.csv.gz",
                index=False,
                float_format="%.13g",
                compression={"method": "gzip", "mtime": 0},
            )


if __name__ == "__main__":
    main()
