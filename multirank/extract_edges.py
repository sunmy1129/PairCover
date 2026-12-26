"""Rebuild historical designs and fixed study panels."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "conditional"), str(ROOT)]
import collect as old
from collect import np, pd, refs, prev, cohorts, I, J
from paircover import multirank as model

WORK = Path(os.environ.get("MULTI_WORK", HERE / "work"))
OUT = Path(os.environ.get("MULTI_OUT", HERE / "results"))
for p in [WORK, OUT, WORK / "panels"]:
    p.mkdir(parents=True, exist_ok=True)


def tasks(test):
    if not test:
        return old.data() + old.data(True)
    from new_studies import PROJECTS

    return [(r[0], WORK, 4817210 + i) for i, r in enumerate(PROJECTS)]


def one(task):
    name, folder, seed = task
    cohorts.PROCESSED = folder
    source, target = [cohorts.read_cache(name, t) for t in ("src", "tgt")]
    bank = [r.loc[source.index].values for r in refs()]
    gen = np.random.default_rng(seed)
    rows = []
    joint = []
    for draw in range(20):
        s = source.values[:, gen.permutation(source.shape[1])[:20]]
        idx = np.sort(np.argsort(-s.var(1), kind="stable")[:300])
        genes = source.index[idx]
        ok = genes.isin(target.index)
        mask = ok[I] & ok[J]
        pool, F, inc, entr, Z, p = model.panel(
            s[idx], [r[idx] for r in bank], mask, evaluator=prev.fast
        )
        joint.append((Z, p))
        y = target.loc[genes[ok]].values

        def truth(y):
            tr = np.abs(np.corrcoef(y))[np.triu_indices(len(y), 1)]
            assert np.isfinite(tr).all() and len(tr) == mask.sum() >= 2000
            rank = np.flatnonzero(mask)[np.argsort(-tr, kind="stable")]
            out = np.zeros(len(I), int)
            out[rank] = np.arange(1, len(rank) + 1)
            return out[pool]

        full = truth(y)
        frame = pd.DataFrame(F, columns=model.NAMES)
        frame["project"] = name
        frame["draw"] = draw
        frame["eligible"] = mask.sum()
        frame["edge"] = pool
        frame["rank"] = full
        frame["before"] = -1
        frame["after"] = -1
        frame.loc[inc, "before"] = np.arange(len(inc))
        frame.loc[entr, "after"] = np.arange(len(inc))
        rows.append(frame)
    table = pd.concat(rows, ignore_index=True)
    table.to_pickle(WORK / "panels" / (name + ".pkl"))
    pd.to_pickle(joint, WORK / "panels" / (name + ".joint.pkl"))
    print(name, len(table), flush=True)


if __name__ == "__main__":
    test = "--test" in sys.argv
    with ProcessPoolExecutor(max_workers=int(os.getenv("MULTI_JOBS", "5"))) as pool:
        list(pool.map(one, tasks(test)))
