"""Build private identifier and raw-profile exclusion sets. Nothing is published per participant."""

import csv, gzip, tarfile, hashlib
from locked import WORK, CROSS, REPO, json, verify_lock
from cohorts import profiles, read, DATA
from common import RAW, history_inputs
from reference import digest


def headers(path):
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as ar:
            (member,) = [
                m for m in ar if m.name.endswith("RSEM_genes_normalized__data.data.txt")
            ]
            with ar.extractfile(member) as h:
                line = h.readline().decode()
    else:
        with gzip.open(path, "rt") as h:
            line = h.readline()
    ids = next(csv.reader([line], delimiter="\t"))[1:]
    assert ids and all(col.startswith("TCGA-") for col in ids)
    return {col[:12] for col in ids}


def code(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def raw_profiles(d):
    d.index = d.index.astype(str)
    return profiles(d.sort_index(kind="stable"))


def prior_files():
    geo = history_inputs()
    for f in ("external", "additional", "holdout"):
        geo.update(json.loads((REPO / f"benchmark/code/{f}.json").read_text()))
    for name, row in geo.items():
        if name.startswith("GSE"):
            yield RAW / name, row
    for f in ("inputs", "extension_inputs"):
        for name, row in json.loads((CROSS / (f + ".json")).read_text()).items():
            if not name.startswith("GPL"):
                yield DATA / name, row
    for k, row in json.loads((REPO / "replication/new.json").read_text()).items():
        yield DATA / (k + ".gz"), row


def audit():
    verify_lock()
    gsm, expressions, persons = set(), set(), set()
    series = set()
    projects = set()
    for p, row in prior_files():
        if digest(p) != row["sha256"]:
            raise ValueError(p.name)
        if p.name.startswith("GSE"):
            d, *_ = read(p)
            gsm.update(map(code, d.columns))
            expressions.update(raw_profiles(d))
            series.add(p.name.split(".")[0])
            del d
        else:
            persons.update(map(code, headers(p)))
            projects.add(p.name.split(".")[0])
    assert len(projects) == 21
    result = dict(
        gsm=sorted(gsm),
        expressions=sorted(expressions),
        persons=sorted(persons),
        projects=sorted(projects),
        series=sorted(series),
    )
    (WORK / "exclusions.json").write_text(json.dumps(result))
    print({k: len(v) for k, v in result.items()})


if __name__ == "__main__":
    audit()
