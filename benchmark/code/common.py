from pathlib import Path
import os, sys, json
import numpy as np
import pandas as pd  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from paircover.transfer import unit
from reference import bank, digest
from panel import platform

WORK = Path(os.environ.get("PC_WORK", ROOT / "work")).resolve()
WORK.mkdir(exist_ok=True, parents=True)
OUT = Path(os.environ.get("PC_OUT", ROOT / "results")).resolve()
OUT.mkdir(exist_ok=True, parents=True)
RAW = WORK / "inputs"
HIST = json.loads((ROOT / "code/old_pairs.json").read_text())["pairs"]
TEST = json.loads((ROOT / "studies.json").read_text())


def load_maps():
    return {
        p: platform(RAW / (p + ending))
        for p, ending in [
            ("GPL570", ".annot.gz"),
            ("GPL96", ".annot.gz"),
            ("GPL13667", ".head.gz"),
        ]
    }


def history_inputs():
    src = json.loads((ROOT / "code/resources.json").read_text())
    src.update(
        {
            k + ".txt.gz": v
            for k, v in json.loads((ROOT / "code/history.json").read_text()).items()
        }
    )
    return src


def verify_inputs(resources):
    for name, row in resources.items():
        if digest(RAW / name) != row["sha256"]:
            raise ValueError("Input checksum mismatch: " + name)


def references():
    refs, hashes = bank(RAW)
    universe = refs[0].index
    for r in refs[1:]:
        universe = universe.intersection(r.index)
    return [r.loc[universe.sort_values()] for r in refs], hashes


def response(tgt, genes, support):
    R = np.corrcoef(tgt.loc[genes[support]].values)
    return unit(abs(R[np.triu_indices(len(R), 1)]))


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.13g")
