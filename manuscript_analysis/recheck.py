"""Independently reconstruct study inputs from locally cached, public Xena gz files.
Usage: python recheck.py path_to_folder_with_THCA.gz_and_other_targets
Writes no individual data. Asserts equality to the full sensitivity table.
"""

import gzip, hashlib, json, sys, tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import common

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def assemble(folder, dest):
    labels = pd.read_csv(
        DATA / "source_labels.csv.gz", dtype=str, keep_default_na=False
    )
    access = json.loads((DATA / "xena.json").read_text())
    for r in pd.read_csv(DATA / "targets.csv").itertuples(index=False):
        path = folder / (r.target + ".gz")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == access[r.target]["sha256"]
        )
        with gzip.open(path, "rt") as f:
            names = next(f).rstrip("\n").split("\t")[1:]
        pairs = {}
        for name in names:
            patient, typ = name.rsplit("-", 1)
            if typ == "01" or (
                typ == "06" and r.target == "SKCM" and patient not in pairs
            ):
                pairs[patient] = name
        names = sorted(pairs.values())
        assert len(names) == r.participants
        frame = pd.read_csv(
            path,
            sep="\t",
            index_col=0,
            keep_default_na=False,
            na_values=["NA", "NaN", "null", ""],
            low_memory=False,
        )
        frame = frame.loc[frame.index.notna(), names].apply(pd.to_numeric)
        frame = frame[np.isfinite(frame.to_numpy()).all(axis=1)]
        frame = frame.groupby(frame.index.astype(str).str.strip().str.upper()).median()
        frame = frame.loc[frame.var(axis=1) > 0]
        genes = labels.loc[
            (labels.organ == r.organ) & (labels.method == "Learn"), "gene"
        ].to_list()
        use = [g for g in genes if g in frame.index]
        assert len(use) == r.mapped_300
        np.savez(
            dest / (r.organ + "_300.npz"),
            genes=np.array(use, dtype=str),
            y=frame.loc[use].to_numpy(),
        )
        print(r.target, len(names), len(use), flush=True)


def main(folder):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        assemble(folder, tmp)
        out = common.run(DATA / "source_labels.csv.gz", tmp, save=False)
        pd.testing.assert_frame_equal(
            pd.read_csv(DATA / "common.csv"),
            out,
            check_exact=False,
            rtol=1e-10,
            atol=1e-11,
        )
    print("Independent Xena replay agrees with all rows in data/common.csv.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
