"""Fetch checksummed public inputs. Complete metadata and matrix checks before scoring."""

import os, sys, json, csv, gzip, subprocess, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from fit_calibration import HERE, ROOT, OUT, np, pd

sys.path.insert(0, str(ROOT / "risk"))
import external as prev
from external import code, raw_profiles, platform, load_maps, cohorts, refs
from locked import WORK as OLD

WORK = Path(os.environ.get("CAL_WORK", HERE / "work"))
DATA = WORK / "data"
DATA.mkdir(parents=True, exist_ok=True)
TASKS = [
    ("Prostate", "70769", "10558", 94, "54460", "RNA", 100),
    ("Melanoma", "22153", "6102", 57, "78220", "RNA", 26),
    ("Lung", "43458", "6244", 80, "81089", "RNA", 108),
    ("Psoriasis", "14905", "570", 33, "54456", "RNA", 72),
    ("Kidney", "16449", "6480", 52, "40435", "10558", 101),
    ("Bladder", "13507", "6102", 165, "48075", "6947", 142),
    ("Ovary", "32063", "6480", 40, "40595", "570", 32),
    ("Colon", "74602", "6104", 30, "44076", "13667", 98),
]


def fetch(download):
    manifest = json.loads((HERE / "inputs.json").read_text())
    for n, v in manifest.items():
        f = DATA / n
        if not f.exists() and download:
            part = f.with_suffix(".download")
            while not part.exists() or part.stat().st_size < v["size"]:
                lo = part.stat().st_size if part.exists() else 0
                hi = min(v["size"], lo + 2200000)
                b = subprocess.run(
                    [
                        "curl",
                        "-fLsS",
                        "--retry",
                        "6",
                        "--max-time",
                        "150",
                        "-r",
                        f"{lo}-{hi - 1}",
                        v["url"],
                    ],
                    capture_output=True,
                    check=True,
                ).stdout
                if len(b) != hi - lo:
                    raise ValueError(f"Unexpected response length for {n}")
                with part.open("ab") as h:
                    h.write(b)
            if prev.digest(part) != v["sha256"]:
                raise ValueError(n)
            part.replace(f)
        if prev.digest(f) != v["sha256"]:
            raise ValueError(n)


def metadata(path):
    with gzip.open(path, "rt", errors="replace") as h:
        rows = []
        for r in csv.reader(h, delimiter="\t"):
            if r and r[0] == "!series_matrix_table_begin":
                break
            if r and r[0].startswith("!Sample_"):
                rows.append(r)
    return {r[0][8:]: r[1:] for r in rows}, [
        r[1:] for r in rows if r[0] == "!Sample_characteristics_ch1"
    ]


def melanoma(path):
    with zipfile.ZipFile(path) as arc:
        strings = [
            "".join(x.itertext())
            for x in ET.fromstring(arc.read("xl/sharedStrings.xml"))
        ]
        names = None
        labels = []
        values = []
        with arc.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                if names is None:
                    names = [strings[int(c[0].text)] for c in row]
                    assert names[0] == "Gene" and len(names) == 29
                elif len(row) == 29 and row[0].get("t") == "s":
                    labels.append(strings[int(row[0][0].text)])
                    values.append(
                        [
                            float(c[0].text)
                            if len(c) and c.get("t", "n") == "n"
                            else np.nan
                            for c in row[1:]
                        ]
                    )
                row.clear()
    return pd.DataFrame(values, index=labels, columns=names[1:])


def rna(n):
    meta, attr = metadata(DATA / (n + ".gz"))
    path = DATA / (n + "_0.gz")
    if n == "54460":
        with gzip.open(path, "rt") as f:
            records = csv.reader(f, delimiter="\t")
            next(records)
            ids = next(records)[2:]
        assert set(ids) == {
            s.split(": ", 1)[1]
            for s in next(a for a in attr if a[0].startswith("external id:"))
        }
        q = pd.read_csv(
            path,
            sep="\t",
            skiprows=16,
            header=None,
            low_memory=False,
            na_values=["#NUM!"],
        )
        y = q.iloc[:, 2:].copy()
        y.index = q[1]
        y.columns = ids
        y = y.loc[:, ~y.columns.duplicated()]
    elif n == "78220":
        y = melanoma(path)
        assert set(a.split(".")[0] for a in y.columns) == set(meta["title"])
        y = y[
            [s for s in y.columns if s.endswith(".baseline") and s != "Pt27B.baseline"]
        ]
    elif n == "81089":
        y = pd.read_csv(path, sep="\t", index_col=0)
        y = y.rename(columns={"L608T_2122": "L608T", "L771T_1": "L771T"})
        cols = [
            t
            for t, h in zip(
                meta["title"], next(a for a in attr if a[0].startswith("histology:"))
            )
            if h == "histology: 2"
        ]
        y = y[cols].replace(-1, np.nan)
        mapping = pd.read_csv(HERE / "symbols.tsv.gz", sep="\t", index_col=0).Symbol
        y.index = y.index.map(mapping)
    elif n == "54456":
        with gzip.open(path, "rt") as h:
            shared = set(h.read().split())
        y = pd.read_csv(DATA / "54456_1.gz", sep="\t", index_col=0)
        keep = [
            t
            for t, h in zip(meta["title"], meta["source_name_ch1"])
            if h == "Psoriasis_skin" and t not in shared
        ]
        y = y[keep]
    else:
        raise ValueError(n)
    y = y[y.index.notna()].astype(float)
    assert y.columns.is_unique and y.min().min() >= 0
    return y, meta["geo_accession"]


def array(n, pl):
    x, label, names, attr = cohorts.read(DATA / (n + ".gz"))
    assert label == "GPL" + pl
    filters = {
        "14905": "Skin biopsy, lesional",
        "16449": "Renal Clear Cell Carcinoma",
        "40435": "ccRCC tumour tissue",
        "13507": "Primary bladder cancer",
        "40595": "Microdissected ovarian tumor epthelial component",
        "44076": "Primary colon adenocarcinoma cells",
    }
    ok = np.ones(len(names), bool)
    if n in filters:
        ok = np.array(names) == filters[n]
    if n == "43458":
        ok = np.array(["histology: Lung adenocarcinoma" in a for a in zip(*attr)])
    if n == "74602":
        ok = np.array(["tissue type: Tumor tissue" in a for a in zip(*attr)])
    ids = list(x.columns)
    x = x.loc[:, ok].astype(float)
    return x, ids


def clean(a, pl, maps):
    x = a.copy()
    if pl != "RNA":
        x.index = x.index.astype(str)
        x.index = x.index.map(maps["GPL" + pl])
    x = x[x.index.notna()].replace([np.inf, -np.inf], np.nan).dropna()
    x.index = x.index.str.strip().str.upper()
    x = x[x.index.str.fullmatch(r"[A-Z][A-Z0-9.\-]{1,14}")]
    lo, hi = np.percentile(x, [0, 99])
    mode = "supplied"
    if pl == "RNA" or hi > 100:
        x = np.arcsinh(x) / np.log(2) if lo < 0 else np.log2(x + 1)
        mode = "asinh_log2" if lo < 0 else "log2p1"
    x = x.groupby(level=0).median()
    return x.loc[np.ptp(x.values, axis=1) > 0], mode


def inventory():
    old = json.loads((OLD / "exclusions.json").read_text())
    ser = set(old["series"]) | set(
        (ROOT / "confirmation/prior_accessions.txt").read_text().split()
    )
    gsm = set(old["gsm"])
    prof = set(old["expressions"])
    for t, g, *_ in prev.PROJECTS:
        ser.add(g)
        z = json.loads((OLD / "ready" / (t + ".json")).read_text())
        gsm.update(z["gsm"])
        prof.update(z["expressions"])
    prev.fetch()
    for t, g, _, _, s, _ in prev.TASKS:
        ser.update([g, s])
        p = prev.DATA / (g + ("-GPL570" if g == "GSE43346" else "") + ".gz")
        a, *_ = cohorts.read(p)
        gsm.update(map(code, a.columns))
        prof.update(raw_profiles(a))
        meta, _ = metadata(prev.DATA / (s[3:] + ".meta.gz"))
        gsm.update(map(code, meta["geo_accession"]))
    return ser, gsm, prof


def prep():
    prev.verify_lock()
    fetch("--download" in sys.argv)
    maps = load_maps()
    for pl in ["10558", "6102", "6244", "6947"]:
        maps["GPL" + pl] = platform(DATA / ("L" + pl + ".gz"))
    for pl in ["6104", "6480"]:
        maps["GPL" + pl] = platform(OLD / "raw" / ("GPL" + pl + ".annot.gz"))
    ser, gsm, prof = inventory()
    rows = []
    for t, g, pg, ng, s, ps, ns in TASKS:
        row = dict(
            project=t,
            source="GSE" + g,
            source_n=ng,
            source_type="GPL" + pg,
            target="GSE" + s,
            target_n=ns,
            target_type="RNA" if ps == "RNA" else "GPL" + ps,
        )
        source_genes = None
        for side, n, pl, count in [("src", g, pg, ng), ("tgt", s, ps, ns)]:
            assert "GSE" + n not in ser, n
            ser.add("GSE" + n)
            a, ids = rna(n) if pl == "RNA" else array(n, pl)
            current = set(map(code, ids))
            assert len(ids) == len(current) and not gsm & current, n
            gsm.update(current)
            hashes = set(raw_profiles(a.copy()))
            assert len(hashes) == a.shape[1] == count and not prof & hashes, (
                n,
                len(hashes),
                a.shape,
                len(prof & hashes),
            )
            prof.update(hashes)
            x, mode = clean(a, pl, maps)
            support = refs()[0].index if side == "src" else source_genes
            x = x.loc[x.index.isin(support)].sort_index()
            if side == "src":
                source_genes = x.index
            assert (
                len(x) > 1000
                and np.all(np.ptp(x.values, axis=1) > 0)
                and len(set(cohorts.profiles(x))) == count
            ), (n, x.shape)
            row[side + "_transform"] = mode
            row[side + "_genes"] = len(x)
            np.savez(
                WORK / (t + "_" + side + ".npz"),
                genes=np.array(x.index.tolist()),
                X=x.values,
            )
            print(n, x.shape, mode, flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "studies.csv", index=False)


if __name__ == "__main__":
    prep()
