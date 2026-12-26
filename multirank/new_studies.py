"""Check metadata, platform coverage and profile overlap before scoring."""

from extract_edges import *
import studies as previous
from collect import history
import json, subprocess

DATA = WORK / "data"
DATA.mkdir(parents=True, exist_ok=True)
SCREENED = [
    ("Synovium", "36700", "570", "55235", "96"),
    ("Myocardium", "42955", "6244", "1869", "96"),
    ("Breast", "10810", "570", "25065", "96"),
    ("Cutaneous", "23376", "570", "46517", "96"),
    ("Fibrosis", "53845", "6480", "110147", "6244"),
    ("Muscle", "19420", "570", "25462", "570"),
    ("Adenocarcinoma", "14814", "96", "13213", "6480"),
    ("Thyroid", "29265", "570", "58545", "96"),
    ("Nasopharynx", "12452", "570", "53819", "6480"),
    ("Hepatic", "48452", "11532", "130970", "RNA"),
    ("Stroke", "22255", "570", "16561", "6883"),
    ("Placenta", "25906", "6102", "24129", "6244"),
    ("Allograft", "50058", "570", "9493", "570"),
    ("Colorectal", "33114", "570", "21815", "6480"),
    ("Skin", "53552", "570", "41664", "570"),
]


# GSE16561 has no probes surviving the locked complete-case filter.
PROJECTS = [r for r in SCREENED if r[0] != "Stroke"]


def fetch():
    for name, info in json.loads((HERE / "inputs.json").read_text()).items():
        path = DATA / name
        if not path.exists() and "--download" in sys.argv:
            part = path.with_suffix(".part")
            while not part.exists() or part.stat().st_size < info["size"]:
                start = part.stat().st_size if part.exists() else 0
                end = min(start + 900000, info["size"])
                body = subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "6",
                        "--max-time",
                        "75",
                        "-r",
                        f"{start}-{end-1}",
                        info["url"],
                    ],
                    check=True,
                    capture_output=True,
                ).stdout
                if len(body) != end - start:
                    raise ValueError(name)
                with part.open("ab") as h:
                    h.write(body)
            if prev.digest(part) != info["sha256"]:
                raise ValueError(name)
            part.replace(path)
        if prev.digest(path) != info["sha256"]:
            raise ValueError(name)


def read(n, pl):
    file = DATA / (n + ".gz")
    m, attr = history.metadata(file)
    if n == "130970":
        x = pd.read_csv(DATA / "130970_0.gz", index_col=0)
        assert x.columns.tolist() == list(m["title"]) and x.min().min() >= 0
        lookup = pd.read_csv(HERE / "entrez.csv.gz", index_col=0)
        x.index = x.index.map(lookup.Symbol)
        return x, m["geo_accession"]
    d, label, names, attrs = cohorts.read(file)
    assert label == "GPL" + pl, (n, label, pl)
    patients = set()

    def include(i):
        name = names[i]
        a = [v[i] for v in attrs]
        if n == "10810":
            return "tumor (t) vs healthy (s): T" in a
        if n == "46517":
            return "tissue type: Metastatic Melanoma" in a
        if n == "53845":
            return "diagnosis: IPF" in a
        if n == "110147":
            return "disease state: Idiopathic pulmonary fibrosis" in a
        if n == "19420":
            return "group: T2DM T52" not in a
        if n == "14814":
            return "Histology type: ADC" in a
        if n == "29265":
            return "tissue: Papillary thyroid carcinoma" in a
        if n == "58545":
            return "type of thyroid tissue: papillary thyroid carcinoma" in a
        if n == "48452":
            return "bariatric surgery: after surgery" not in a
        if n == "9493":
            key = m["title"][i].split(",")[0]
            if "control kidney" in name or key in patients:
                return False
            patients.add(key)
        if n == "33114":
            return name == "Primary tumor resection"
        if n == "21815":
            return name == "colorectal cancer"
        if n == "53552":
            return name == "Lesional skin biopsy from psoriasis patient, pre-treatment"
        if n == "41664":
            return name == "Lesional skin biopsy from psoriasis patient"
        return True

    return d.loc[:, [include(i) for i in range(len(names))]].astype(float), list(
        d.columns
    )


def inventory():
    ser, gsm, prof = previous.prior()
    for _, g, pg, _, s, ps, _ in previous.TASKS:
        for n, pl in [(g, pg), (s, ps)]:
            a, ids = previous.read(n, pl)
            ser.add("GSE" + n)
            gsm.update(map(history.code, ids))
            prof.update(history.raw_profiles(a))
    return ser, gsm, prof


def maps_for_inputs():
    maps = history.load_maps()
    for pl in ["6244", "6102"]:
        maps["GPL" + pl] = history.platform(history.DATA / ("L" + pl + ".gz"))
    maps["GPL6480"] = history.platform(history.OLD / "raw" / "GPL6480.annot.gz")
    for pl in ["11532", "6883"]:
        if (DATA / ("L" + pl + ".gz")).is_file():
            maps["GPL" + pl] = history.platform(DATA / ("L" + pl + ".gz"))
    return maps


def prep():
    fetch()
    omitted, _ = read("16561", "6883")
    assert omitted.shape == (24424, 63) and omitted.dropna().empty
    ser, gsm, prof = inventory()
    maps = maps_for_inputs()
    rows = []
    for t, g, pg, s, ps in PROJECTS:
        row = dict(
            project=t,
            source="GSE" + g,
            source_platform="GPL" + pg,
            target="GSE" + s,
            target_platform="GPL" + ps if ps != "RNA" else ps,
        )
        support = refs()[0].index
        for side, n, pl in [("src", g, pg), ("tgt", s, ps)]:
            a, ids = read(n, pl)
            count = a.shape[1]
            assert count >= 20 and "GSE" + n not in ser
            row["source_n" if side == "src" else "target_n"] = count
            ser.add("GSE" + n)
            samples = set(map(history.code, ids))
            hashes = set(history.raw_profiles(a.copy()))
            assert len(samples) == len(ids) and not samples & gsm, (
                n,
                len(samples & gsm),
            )
            assert len(hashes) == count == a.shape[1] and not hashes & prof, (
                n,
                a.shape,
                len(hashes),
                len(hashes & prof),
            )
            gsm.update(samples)
            prof.update(hashes)
            x, mode = history.clean(a, pl, maps)
            x = x.loc[x.index.isin(support)].sort_index()
            assert len(x) > 1000 and len(set(cohorts.profiles(x))) == count, (
                n,
                x.shape,
            )
            support = x.index
            row[side + "_genes"] = len(x)
            row[side + "_transform"] = mode
            np.savez_compressed(
                WORK / (t + "_" + side + ".npz"),
                genes=np.array(x.index.tolist()),
                X=x.values,
            )
            print(t, n, x.shape, mode, flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "studies.csv", index=False)


if __name__ == "__main__":
    prep()
