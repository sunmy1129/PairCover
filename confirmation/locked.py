"""Paths and checks for the frozen cross-platform experiment."""

from pathlib import Path
import os, sys, json

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CROSS = REPO / "crossplatform"
WORK = Path(os.environ.get("CONFIRM_WORK", HERE / "work")).resolve()
OUT = Path(os.environ.get("CONFIRM_OUT", HERE / "results")).resolve()
RAW = WORK / "raw"
for folder in [WORK, OUT, RAW, WORK / "ready", WORK / "scores"]:
    folder.mkdir(exist_ok=True, parents=True)
os.environ["CROSS_OUT"] = str(CROSS / "results")
sys.path.insert(0, str(CROSS))
from shared import refs, np, pd  # noqa: F401
from reference import digest

PROJECTS = json.loads((HERE / "projects.json").read_text())


def verify_lock():
    for row in (HERE / "LOCK.sha256").read_text().splitlines():
        key, filepath = row.split("  ")
        if digest(REPO / filepath) != key:
            raise ValueError(f"Frozen input changed: {filepath}")
    old = set((HERE / "prior_accessions.txt").read_text().splitlines())
    assert not old.intersection(r[1] for r in PROJECTS)
    assert len({r[0] for r in PROJECTS}) == len({r[1] for r in PROJECTS}) == 10


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.13g")
