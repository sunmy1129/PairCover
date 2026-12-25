"""Resumable downloads with exact size and SHA-256 checks. No patient data are uploaded."""

import argparse, subprocess
from pathlib import Path
from locked import json, digest, RAW, HERE, CROSS, REPO, verify_lock
from cohorts import DATA
from common import history_inputs, RAW as HIST


def inventory():
    geo = history_inputs()
    for name in ["external", "additional", "holdout"]:
        geo.update(json.loads((REPO / f"benchmark/code/{name}.json").read_text()))
    prior = {}
    for name in ("inputs", "extension_inputs"):
        prior.update(json.loads((CROSS / (name + ".json")).read_text()))
    for t, row in json.loads((REPO / "replication/new.json").read_text()).items():
        prior[t + ".gz"] = row
    new = json.loads((HERE / "inputs.json").read_text())
    return [(HIST, geo), (DATA, prior), (RAW, new)]


def get(path, row, download):
    if path.is_file():
        if digest(path) != row["sha256"]:
            raise ValueError(f"Input mismatch {path.name}")
        return
    if not download:
        raise FileNotFoundError(path)
    if path.name == "GPL13667.head.gz":
        from fetch import get as historical

        historical(path, row)
        return
    tmp = Path(str(path) + ".part")
    while True:
        start = tmp.stat().st_size if tmp.exists() else 0
        if start == row["size"]:
            break
        if start > row["size"]:
            raise ValueError("Local partial file too large")
        end = min(row["size"], start + 3000000)
        response = subprocess.run(
            [
                "curl",
                "-fLsS",
                "--max-time",
                "420",
                "--connect-timeout",
                "30",
                "-r",
                f"{start}-{end - 1}",
                row["url"],
            ],
            capture_output=True,
        )
        if response.returncode:
            raise RuntimeError(
                f"Rerun after the host is available. {response.stderr.decode()[:120]}"
            )
        if len(response.stdout) != end - start:
            raise ValueError(f"Unexpected byte range {path.name}")
        with tmp.open("ab") as h:
            h.write(response.stdout)
    if digest(tmp) != row["sha256"]:
        raise ValueError(path.name)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    flags = parser.parse_args()
    verify_lock()
    for base, files in inventory():
        base.mkdir(parents=True, exist_ok=True)
        for name, row in files.items():
            get(base / name, row, flags.download)
        print("Verified", len(files), "inputs", flush=True)
