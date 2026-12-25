from pathlib import Path
import sys, os, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO), str(REPO / "benchmark/code")]
os.environ.setdefault("PC_WORK", str(REPO / "benchmark/work"))
WORK = Path(os.environ.get("CROSS_WORK", HERE / "work"))
OUT = Path(os.environ.get("CROSS_OUT", HERE / "results"))
for p in (WORK / "learning", OUT):
    p.mkdir(parents=True, exist_ok=True)
from prepare import CACHE, EXTRA, FINAL
from common import HIST, TEST, response
from paircover.predict import stack  # noqa: F401
from paircover.tail import measure, COLUMNS, VIEWS  # noqa: F401
from paircover.transfer import unit, center_columns  # noqa: F401
from paircover.consensus import normalize  # noqa: F401
from paircover.reliable import predict_features, alignment, concordance  # noqa: F401

I, J = np.triu_indices(300, 1)
BANK = None
RC1 = json.loads((REPO / "paircover/reliable.json").read_text())["models"]["20"]
LEGACY = json.loads((REPO / "paircover/weights.json").read_text())["weights"]["300"]
DEV = TEST + EXTRA + FINAL


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.13g")


def refs():
    global BANK
    if BANK is None:
        BANK = [pd.read_pickle(CACHE / f"bank{i}") for i in range(10)]
    return BANK


def panels(src, tgt, seed):
    genes = src.index.intersection(refs()[0].index).sort_values()
    arrays = [r.loc[genes].values for r in refs()]
    x = src.loc[genes].values
    rng = np.random.default_rng(seed)
    if x.shape[1] < 20:
        raise ValueError("At least 20 source samples required")
    for d in range(20):
        sub = x[:, rng.permutation(x.shape[1])[:20]]
        take = np.sort(np.argsort(-sub.var(1), kind="stable")[:300])
        chosen = genes[take]
        mat = sub[take]
        q = stack(mat, [r[take] for r in arrays])
        xall = measure(mat, q)
        support = chosen.isin(tgt.index)
        keep = support[I] & support[J]
        if keep.sum() < 2000:
            raise ValueError("Insufficient mapped genes")
        y = response(tgt, chosen, support)
        order = np.argsort(-y, kind="stable").argsort()
        yield d, chosen, q, xall, keep, y, order


def geo(i, train):
    task, g, h, _, _ = (HIST if train else DEV)[i]
    src, tgt = (pd.read_pickle(CACHE / a) for a in (g, h))
    return task, panels(src, tgt, (20261220 if train else 202612200) + i)


def top(v, k=100):
    return np.argsort(-v, kind="stable")[:k]
