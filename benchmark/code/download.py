"""Checksummed GEO input downloader with resumable byte ranges."""

from common import json, sys, history_inputs, ROOT, RAW
from fetch import get

if __name__ == "__main__":
    raw = history_inputs()
    if len(sys.argv) == 1:
        raw.update(json.loads((ROOT / "code/external.json").read_text()))
        raw.update(json.loads((ROOT / "code/additional.json").read_text()))
        raw.update(json.loads((ROOT / "code/holdout.json").read_text()))
    elif sys.argv[1:] != ["--training-only"]:
        raise SystemExit("usage: python code/download.py [--training-only]")
    RAW.mkdir(exist_ok=True, parents=True)
    for k, row in raw.items():
        get(RAW / k, row)
        print("verified", k, flush=True)
