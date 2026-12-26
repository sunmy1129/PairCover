"""Read 45 development comparisons only, including the former 14-pair test set."""

import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "multirank")]
import numpy as np, pandas as pd
from paircover import multirank as m

WORK = Path(os.environ.get("BUDGET_WORK", HERE / "work"))
OUT = Path(os.environ.get("BUDGET_OUT", HERE / "results"))
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def historical():
    path = ROOT / "multirank/results"
    with np.load(path / "training.npz", allow_pickle=False) as u:
        a = pd.DataFrame(u["X"], columns=u["columns"])
        cols = list(a.columns)
        a["project"] = u["projects"][u["project_index"]]
        for k in ["draw", "eligible", "rank"]:
            a[k] = u[k].astype(int)
    with np.load(path / "audit.npz", allow_pickle=False) as u:
        b = pd.DataFrame(u["arr_1"][:, 2:], columns=m.NAMES)[cols].copy()
        lengths = np.diff(u["arr_2"], axis=1).ravel()
        b["project"] = np.repeat(u["arr_0"][:, 0], lengths)
        b["draw"] = np.repeat(u["arr_0"][:, 1].astype(int), lengths)
        b["eligible"] = np.repeat(u["arr_3"], lengths)
        b["rank"] = u["arr_7"]
    d = pd.concat([a, b], ignore_index=True)
    d["label"] = (d["rank"] <= d.eligible // 20).astype(int)
    d["group"] = d.groupby(["project", "draw"], sort=False).ngroup()
    d["fold"] = pd.factorize(d.project, sort=True)[0] % 5
    assert d.project.nunique() == 45 and d.group.nunique() == 900
    return d
