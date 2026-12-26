"""A separate follow-up cohort for the 31-study recruitment decision."""

import screen8 as first
from common8 import *
from screen8 import prev, history, cohorts, refs, maps_for_inputs
from pathlib import Path
import subprocess

DATA = WORK / "second" / "data"
DATA.mkdir(parents=True, exist_ok=True)
PAIRS = [
    ("Nasal", "Airways", "19187", "6244", "41861", "570"),
    ("Bronchial", "Airways", "4115", "96", "43696", "6480"),
    ("Pulmonary", "Pulmonary", "31547", "96", "3141", "570"),
    ("Skeletal", "Skeletal", "6011", "96", "28422", "570"),
    ("Prostatic", "Prostatic", "8218", "96", "70768", "10558"),
    ("Oral", "Oral", "3292", "570", "23558", "6480"),
    ("Glioma", "Glioma", "36245", "570", "53733", "570"),
    ("Colonic", "Colonic", "18105", "570", "83889", "10558"),
    ("Breast", "Breast", "20271", "96", "37751", "6244"),
    ("Pancreas", "Pancreas", "28735", "6244", "55643", "6480"),
    ("Ovarian", "Ovarian", "12172", "570", "51373", "570"),
    ("Follicular", "Follicular", "27155", "96", "82208", "570"),
]


def read(n, pl, initial=False):
    raw, label, names, attrs = cohorts.read(DATA / (n + ".gz"))
    assert label == "GPL" + pl

    def keep(k, at):
        return {
            "41861": "tissue: Upper airway (Nasal)" in at,
            "4115": "Sample from smoker NOT diagnosed with cancer" in at,
            "31547": k == "Lung adenocarcinoma",
            "28422": "training state: Untrained" in at and "time point: Basal" in at,
            "8218": k == "prostate cancer sample",
            "70768": "sample type: Tumour" in at,
            "23558": k == "Oral Tumor Tissue",
            "18105": "tissue: cancer, LCM" in at,
            "83889": "tissue: colorectal carcinoma" in at,
            "37751": k == "Human Breast Tumor",
            "28735": "tissue: T" in at,
            "55643": k == "Pancreatic Tumour, resection",
            "12172": k == "Ovarian Carcinoma, Serous",
            "27155": k.startswith("Follicular Thyroid"),
        }.get(n, True)

    idx = [keep(k, [r[i] for r in attrs]) for i, k in enumerate(names)]
    return raw.loc[:, idx].astype(float), list(raw.columns)


def screen(pairs, maps, known, save=True):
    original = first.read
    first.read = read
    rows = []
    excluded = []
    try:
        for t in pairs:
            try:
                rows.append(first.screen(t, maps, known, save))
            except ValueError as e:
                excluded.append([t[0], str(e)])
    finally:
        first.read = original
    return rows, excluded


def roster():
    return pd.read_csv(HERE / "results/follow_studies.csv")


def tasks():
    return [
        (r.block, r.project, d, 819226 + 2 * i + int(d == "ba"))
        for i, r in enumerate(roster().itertuples())
        for d in ("ab", "ba")
    ]


if __name__ == "__main__":
    maps = maps_for_inputs()
    known = first.inventory()
    for t in first.PAIRS:
        first.screen(t, maps, known, save=False)
    spec = json.loads((HERE / "follow_inputs.json").read_text())
    for n, v in spec["files"].items():
        dest = DATA / (n + ".gz")
        if "--download" in sys.argv and not dest.exists():
            part = dest.with_suffix(".part")
            with part.open("wb") as g:
                for k in range(0, v["size"], 1000000):
                    e = min(k + 1000000, v["size"])
                    buf = subprocess.check_output(
                        ["curl", "-fsSL", "--retry", "6", "-r", f"{k}-{e-1}", v["url"]]
                    )
                    assert len(buf) == e - k
                    g.write(buf)
            assert prev.digest(part) == v["sha256"]
            part.replace(dest)
        assert prev.digest(dest) == v["sha256"]
    rows, excluded = screen(
        [p for p in PAIRS if p[2] in spec["files"] and p[4] in spec["files"]],
        maps,
        known,
    )
    assert excluded == spec["excluded"]
    pd.testing.assert_frame_equal(pd.DataFrame(rows), roster())
