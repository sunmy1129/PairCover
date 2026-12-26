import os, sys, json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "increment")]
from common8 import m, pd, np, ep, budget, matched, WORK as ARCHIVE
from paircover import context as ctx, admission as adm
from functools import lru_cache

WORK = Path(os.environ.get("ROBUST_WORK", BASE / "work"))
OUT = Path(os.environ.get("ROBUST_OUT", BASE / "results"))
for d in [WORK, OUT]:
    d.mkdir(exist_ok=True, parents=True)
JOBS = int(os.getenv("RANK_JOBS", "4"))
DIMS = list(m.SUPPORT) + list(ep.COLUMNS) + list(ctx.MARGINAL) + list(ctx.CONTEXT)


def archive_roster():
    return pd.concat(
        [
            pd.read_csv(ROOT / "increment/results" / name)
            for name in ("studies.csv", "follow_studies.csv")
        ],
        ignore_index=True,
    )


@lru_cache(maxsize=1)
def library():
    out = []
    for name in archive_roster().project:
        for side in ("a", "b"):
            with np.load(ARCHIVE / f"{name}_{side}.npz") as a:
                genes = pd.Index(a["genes"])
                assert genes.is_unique
                x = ctx.normalize(a["X"])
                out.append((genes, np.vstack((x, np.zeros(x.shape[1])))))
    return out


def panels(genes):
    for names, x in library():
        yield x[names.get_indexer(genes)]
