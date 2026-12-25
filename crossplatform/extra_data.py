"""Six previously archived TCGA targets used for an exploratory extension."""

import importlib.util, subprocess, sys
from shared import WORK, HERE, REPO, json, np, pd, save, refs
from cohorts import (
    DATA,
    PROCESSED,
    cache,
    tcga,
    development,
    read,
    select,
    profiles,
    TASKS,
)
from reference import digest
from common import load_maps

EXTRA = json.loads((HERE / "extension.json").read_text())


def prepare():
    manifest = json.loads((HERE / "extension_inputs.json").read_text())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for k, v in manifest.items():
        path = DATA / k
        if not path.exists() and "--download" in sys.argv:
            temp = DATA / (k + ".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "1500",
                    "--connect-timeout",
                    "20",
                    "-C",
                    "-",
                    "-o",
                    str(temp),
                    v["url"],
                ],
                check=True,
            )
            if digest(temp) != v["sha256"]:
                raise ValueError(k)
            temp.replace(path)
        if digest(path) != v["sha256"]:
            raise ValueError(k)
    spec = importlib.util.spec_from_file_location(
        "earlier_panel", REPO / "code/panel.py"
    )
    earlier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(earlier)
    raw = WORK / "extra" / "inputs"
    raw.mkdir(exist_ok=True, parents=True)
    maps = load_maps()
    seen, hashes = development()
    for _, t, g, n in TASKS:
        data, _, names, attrs = read(DATA / (g + ".gz"))
        keep = select(t, names, attrs)
        seen.update(data.columns[keep])
        hashes.update(profiles(data.loc[:, keep]))
    people = set()
    rows = []
    for t, g, n in EXTRA:
        path = raw / (g + ".txt.gz")
        if not path.exists():
            path.symlink_to((DATA / path.name).resolve())
        src, report, _ = earlier.load(g, n, raw.parent, maps, seen, hashes)
        src = src.loc[src.index.intersection(refs()[0].index)].sort_index()
        tgt = tcga(t, people)
        tgt = tgt.loc[tgt.index.intersection(src.index)]
        cache(t + "_src.npz", src)
        cache(t + "_tgt.npz", tgt)
        rows.append(
            dict(
                project=t,
                source=g,
                source_n=src.shape[1],
                source_genes=len(src),
                target_n=tgt.shape[1],
                common_genes=len(tgt),
            )
        )
        print(rows[-1], flush=True)
    save(pd.DataFrame(rows), "extra_cohorts")


if __name__ == "__main__":
    prepare()
