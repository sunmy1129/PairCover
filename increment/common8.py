from pathlib import Path
import sys, os, json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "budget")]
import history_data as hist
from history_data import np, pd, m
from paircover import endpoint as ep, budget, matched

WORK = Path(os.getenv("INCREMENT_WORK", HERE / "work"))
OUT = Path(os.getenv("INCREMENT_OUT", HERE / "results"))
for d in (WORK, OUT):
    d.mkdir(parents=True, exist_ok=True)


def base():
    x = hist.historical()
    from validate import inputs

    extra = []
    for name, j, n, F, pool, r in inputs():
        y = pd.DataFrame(F, columns=m.NAMES)[list(m.SUPPORT) + ["constant"]]
        y["project"] = "B_" + name
        y["draw"] = j
        y["eligible"] = n
        y["rank"] = r
        y["label"] = (r <= n // 20).astype(int)
        extra.append(y)
    d = pd.concat([x, *extra], ignore_index=True)
    d["group"] = d.groupby(["project", "draw"], sort=False).ngroup()
    d["fold"] = pd.factorize(d.project, sort=True)[0] % 5
    assert d.project.nunique() == 59 and d.group.nunique() == 1180
    return d
