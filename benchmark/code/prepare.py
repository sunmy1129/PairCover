"""Validate GEO inputs and cache expression arrays locally, never in the release."""

import sys
from common import (
    ROOT,
    WORK,
    TEST,
    HIST,
    load_maps,
    references,
    history_inputs,
    verify_inputs,
    json,
    pd,
    save,
)
from series import load_prior, load_external
from panel import load

EXTRA = json.loads((ROOT / "additional.json").read_text())
FINAL = json.loads((ROOT / "holdout.json").read_text())
CACHE = WORK / "cache"


def prepare(extra=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    maps = load_maps()
    if not extra:
        verify_inputs(history_inputs())
        refs, hashes = references()
        for j, r in enumerate(refs):
            r.to_pickle(CACHE / f"bank{j}")
        seen = set()
        for task, a, b, n, m in HIST:
            for g, k in ((a, n), (b, m)):
                df, *_ = load(g, k, WORK, maps, seen, hashes)
                df.to_pickle(CACHE / g)
                print("historical", g, df.shape, flush=True)
        return
    for key in ["external", "additional", "holdout"]:
        verify_inputs(json.loads((ROOT / f"code/{key}.json").read_text()))
    seen, hashes = load_prior()
    rows = []
    for task, a, b, n, m in TEST + EXTRA + FINAL:
        for g, k in ((a, n), (b, m)):
            df, record = load_external(g, k, maps, seen, hashes)
            rows.append(dict(task=task, **record))
            print(task, record, flush=True)
            if record["within_exact_matches"] != (2 if g == "GSE3149" else 0):
                raise ValueError(f"Within-series replicate count {g}")
            if any(
                record[key]
                for key in (
                    "prior_id_matches",
                    "prior_exact_matches",
                )
            ):
                raise ValueError(f"Duplicate check {g}")
            df.to_pickle(CACHE / g)
    save(pd.DataFrame(rows), "screen")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--external"]):
        raise SystemExit("prepare.py [--external]")
    prepare(bool(sys.argv[1:]))
