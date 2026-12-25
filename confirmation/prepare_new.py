"""Validate specimen eligibility and construct arrays without evaluating scores."""

import csv, gzip, sys, zlib, io
from locked import (
    RAW,
    WORK,
    PROJECTS,
    OUT,
    verify_lock,
    refs,
    np,
    pd,
    json,
    save,
    digest,
)
from audit_history import code, raw_profiles
import cohorts
from common import RAW as HIST_RAW
from panel import platform


def matrix_name(g):
    return g + ("-GPL96" if g == "GSE3218" else "") + ".gz"


def lookup(gpl):
    if gpl in ("GPL96", "GPL570"):
        return platform(HIST_RAW / (gpl + ".annot.gz"))
    if gpl != "GPL8432":
        return platform(RAW / (gpl + ".annot.gz"))
    text = zlib.decompressobj(31).decompress((RAW / "GPL8432.soft.gz").read_bytes())
    assert b"!platform_table_end" in text
    body = (
        text.split(b"!platform_table_begin", 1)[1]
        .split(b"!platform_table_end", 1)[0]
        .strip()
    )
    tab = pd.read_csv(
        io.BytesIO(body),
        sep="\t",
        dtype=str,
        usecols=["ID", "Symbol"],
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
    )
    m = tab.set_index("ID").Symbol.str.strip().str.upper()
    assert m.index.is_unique
    return m[m.str.fullmatch(r"[A-Z][A-Z0-9.\-]{1,14}")]


def titles(path):
    with gzip.open(path, "rt", errors="replace") as h:
        return next(
            csv.reader(
                [next(a for a in h if a.startswith("!Sample_title"))], delimiter="\t"
            )
        )[1:]


def select(t, s, a, titles):
    import re

    out = []
    subjects = set()
    for name, meta, title in zip(s, zip(*a), titles, strict=True):
        if t == "TGCT":
            retain = False
            if name == "germ cell tumor":
                k = re.search(r"controls (\d+)[A-Z] ", title)[1]
                retain = k not in subjects
                subjects.add(k)
        else:
            retain = {
                "CHOL": "tissue: Cholangiocarcinoma" in meta,
                "KIRP": name == "Papillary RCC",
                "LGG": name == "Human Brain, cerebral tumor sample",
                "MESO": name == "Malignant Pleural Mesothelioma",
                "PCPG": name == "RNA extracted from primary tumors",
                "READ": "tissue: Rectal Cancer" in meta,
                "SARC": name == "Soft-tissue sarcoma",
                "THYM": "tissue: Fresh Frozen Human Tumors" in meta
                and "dupl" not in title.lower(),
                "UVM": "tissue: Uveal Melanoma (eye)" in meta,
            }[t]
        out.append(retain)
    return np.array(out, bool)


def prep(row):
    t, g, gpl, n, label = row
    hist = json.loads((WORK / "exclusions.json").read_text())
    assert t not in hist["projects"] and g not in hist["series"]
    path = RAW / matrix_name(g)
    d, pl, s, attrs = cohorts.read(path)
    assert pl == gpl
    names = titles(path)
    pick = select(t, s, attrs, names)
    assert pick.sum() == n, (t, pick.sum(), n)
    assert len(set(np.array(names)[pick])) == n
    a = d.loc[:, pick].astype(float)
    ids = list(map(code, a.columns))
    profiles = raw_profiles(a)
    assert len(ids) == len(set(ids)) == len(set(profiles)) == n
    assert not (set(ids) & set(hist["gsm"]) or set(profiles) & set(hist["expressions"]))
    m = lookup(gpl)
    assert m.index.is_unique
    x = a.loc[a.index.intersection(m.index)].replace([np.inf, -np.inf], np.nan).dropna()
    lo, high = np.percentile(x.to_numpy(), [0, 99])
    mode = "supplied"
    if high > 100:
        x = np.arcsinh(x) / np.log(2) if lo < 0 else np.log2(1 + x)
        mode = "asinh/log2" if lo < 0 else "log2p1"
    x.index = m.loc[x.index].values
    x = x.groupby(level=0).median()
    x = x.loc[(x.var(axis=1) > 0) & x.index.isin(refs()[0].index)].sort_index()
    assert len(x) > 300 and len(set(cohorts.profiles(x))) == n
    persons = set()
    cohorts.DATA = RAW
    y = cohorts.broad(t, persons)
    personcodes = sorted(map(code, persons))
    assert not set(personcodes).intersection(hist["persons"])
    y = y.loc[y.index.intersection(x.index)]
    r = dict(
        project=t,
        series=g,
        platform=gpl,
        raw_n=len(s),
        source_n=n,
        target_n=y.shape[1],
        transform=mode,
        genes=len(x),
        joint_genes=len(y),
        overlap_gsm=0,
        duplicate_profiles=0,
        overlap_barcodes=0,
    )
    for side, frame in [("src", x), ("tgt", y)]:
        np.savez(
            WORK / "ready" / f"{t}_{side}.npz",
            X=frame.values,
            genes=np.array(frame.index.tolist()),
        )
    info = {
        "report": r,
        "gsm": ids,
        "expressions": profiles,
        "persons": personcodes,
        "hashes": {f.name: digest(f) for f in [path, RAW / (t + ".tar.gz")]},
    }
    (WORK / "ready" / (t + ".json")).write_text(json.dumps(info))
    print(r, flush=True)


def merge():
    prior = json.loads((WORK / "exclusions.json").read_text())
    keys = ["gsm", "expressions", "persons"]
    initial = {k: set(prior[k]) for k in keys}
    rows = []
    for t, *_ in PROJECTS:
        info = json.loads((WORK / "ready" / (t + ".json")).read_text())
        for k in keys:
            assert not initial[k].intersection(info[k]), (t, k)
            initial[k].update(info[k])
        for name, sha in info["hashes"].items():
            assert digest(RAW / name) == sha
        rows.append(info["report"])
    save(pd.DataFrame(rows), "cohorts")
    (OUT / "screen.json").write_text(
        json.dumps(
            dict(
                prior_counts={k: len(v) for k, v in prior.items()},
                new_counts={k: len(initial[k]) - len(prior[k]) for k in keys},
                common={k: 0 for k in keys},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    verify_lock()
    if "--merge" not in sys.argv:
        for row in PROJECTS:
            if len(sys.argv) == 1 or row[0] in sys.argv:
                prep(row)
    if len(sys.argv) == 1 or "--merge" in sys.argv:
        merge()
