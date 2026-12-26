"""Recreate input panels without evaluating a target ranking."""

import sys, json, subprocess, os
from pathlib import Path
from collect import history, prev, refs, cohorts, pd, np, WORK, HERE, OUT

DATA = WORK / "data"
DATA.mkdir(parents=True, exist_ok=True)
TASKS = [
    ("Metastasis", "8401", "96", 52, "19234", "570", 38),
    ("Colitis", "38713", "570", 23, "59071", "6244", 97),
    ("Carotid", "43292", "6244", 32, "28829", "570", 29),
    ("Lupus", "50772", "570", 61, "81622", "10558", 30),
    ("Nigra", "7621", "570", 25, "20295", "96", 29),
    ("Cardiac", "5406", "96", 86, "116250", "RNA", 37),
    ("Urothelial", "3167", "96", 41, "32548", "6947", 131),
    ("Renal", "15641", "96", 32, "22541", "570", 24),
    ("Gastric", "14210", "571", 145, "35809", "570", 70),
    ("Islets", "41762", "6244", 77, "76894", "570", 103),
]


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
    if n == "116250":
        d = pd.read_csv(DATA / "116250_0.gz", sep="\t")
        assert set(d.columns[2:]) == set(m["title"])
        d.index = d.Common_name
        x = d.loc[d.index.notna(), [v for v in m["title"] if v.startswith("DCM")]]
        assert x.min().min() >= 0
        return x, m["geo_accession"]
    d, label, names, attrs = cohorts.read(file)
    assert label == "GPL" + pl

    def include(i):
        name = names[i]
        a = [v[i] for v in attrs]
        title = m["title"][i]
        if n == "8401":
            return "Genotype: melanoma metastasis" in a
        if n == "19234":
            return title.isdigit()
        if n == "38713":
            return name.endswith("(involved mucosa)")
        if n == "59071":
            return "disease: ulcerative colitis" in a
        if n == "43292":
            return name.startswith("Carotid atheroma")
        if n == "50772":
            return "disease status: SLE" in a
        if n == "81622":
            return title.startswith("SLE")
        if n == "20295":
            return name.endswith("substantia nigra")
        if n == "5406":
            return (
                "systolic heart failure due to idiopathic dilated cardiomyopathy" in a
            )
        if n == "3167":
            return name in ("Bladder tumor tissue", "Bladder timor tissue")
        if n == "15641":
            return name == "cancerous human kidney tissue, clear cell RCC"
        if n == "22541":
            return name == "primary clear-cell renal cell carcinoma"
        if n == "14210":
            return name.startswith("Pretreatment")
        return True

    selected = [include(i) for i in range(len(names))]
    return d.loc[:, selected].astype(float), list(d.columns)


def prior():
    ser, gsm, prof = history.inventory()
    for _, g, pg, _, s, ps, _ in history.TASKS:
        for n, pl in [(g, pg), (s, ps)]:
            a, ids = history.rna(n) if pl == "RNA" else history.array(n, pl)
            ser.add("GSE" + n)
            gsm.update(map(history.code, ids))
            prof.update(history.raw_profiles(a))
    return ser, gsm, prof


def prep():
    prev.verify_lock()
    fetch()
    ser, gsm, prof = prior()
    maps = history.load_maps()
    for pl in ["6244", "10558", "6947"]:
        maps["GPL" + pl] = history.platform(history.DATA / ("L" + pl + ".gz"))
    for pl in ["571"]:
        if (DATA / ("L" + pl + ".gz")).is_file():
            maps["GPL" + pl] = history.platform(DATA / ("L" + pl + ".gz"))
    rows = []
    for t, g, pg, ng, s, ps, ns in TASKS:
        row = dict(
            project=t,
            source="GSE" + g,
            source_n=ng,
            source_platform="GPL" + pg,
            target="GSE" + s,
            target_n=ns,
            target_platform="GPL" + ps if ps != "RNA" else "RNA",
        )
        support = refs()[0].index
        for side, n, pl, count in [("src", g, pg, ng), ("tgt", s, ps, ns)]:
            assert "GSE" + n not in ser, n
            ser.add("GSE" + n)
            a, ids = read(n, pl)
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
