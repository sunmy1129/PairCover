"""Accession and assay screening. Does not compute any external target ranks."""

from history_data import *
import new_studies as earlier
from new_studies import history, cohorts, refs, prev
import json, subprocess, re

DATA = WORK / "data"
DATA.mkdir(parents=True, exist_ok=True)
CANDIDATES = [
    ("Cervix", "9750", "96", "52903", "6244"),
    ("Ventricle", "26887", "6244", "79962", "6244"),
    ("Synovium", "77298", "570", "55457", "96"),
    ("Breast", "10797", "571", "18864", "570"),
    ("Mucosa", "36807", "570", "9452", "570"),
    ("Hippocampus", "1297", "96", "36980", "6244"),
    ("Monocytes", "7158", "570", "56815", "96"),
    ("Huntington", "8762", "570", "1751", "96"),
    ("Parkinson", "72267", "571", "6613", "96"),
    ("Adipose", "40234", "6480", "64567", "10558"),
    ("Glomeruli", "30528", "571", "96804", "17586"),
    ("Spondylitis", "25101", "6947", "18781", "570"),
    ("Coronary", "60993", "6884", "48060", "570"),
    ("Melanoma", "3189", "96", "19293", "570"),
    ("AML", "9476", "96", "48558", "6244"),
]


def studies():
    names = pd.read_csv(HERE / "results/studies.csv").project.tolist()
    assert len(names) == len(set(names))
    return [item for item in CANDIDATES if item[0] in names]


def inventory():
    ser, gsm, prof = earlier.inventory()
    for _, g, pg, s, ps in earlier.SCREENED:
        for n, pl in [(g, pg), (s, ps)]:
            a, ids = earlier.read(n, pl)
            ser.add("GSE" + n)
            gsm.update(map(history.code, ids))
            prof.update(history.raw_profiles(a))
    return ser, gsm, prof


def maps_for_inputs():
    maps = earlier.maps_for_inputs()
    maps["GPL571"] = history.platform(earlier.previous.DATA / "L571.gz")
    for pl in ["10558", "6947"]:
        maps["GPL" + pl] = history.platform(history.DATA / ("L" + pl + ".gz"))
    maps["GPL6884"] = history.platform(prev.DATA / "GPL6884.gz")
    if (DATA / "L17586.gz").is_file():
        maps["GPL17586"] = history.platform(DATA / "L17586.gz")
    return maps


def read(n, pl):
    file = DATA / (n + ".gz")
    m, _ = history.metadata(file)
    x, label, names, attrs = cohorts.read(file)
    if label != "GPL" + pl:
        raise ValueError((n, label, pl))
    seen = set()

    def include(i):
        name = names[i]
        title = m["title"][i]
        a = [v[i] for v in attrs]
        if n == "9750":
            return name.startswith("Cervical cancer_")
        if n == "52903":
            return name == "Cervical cancer biopsy"
        if n == "10797":
            return name == "invasive breast cancer, tumor epithelium"
        if n == "36980":
            return "tissue: Hippocampus" in a
        if n == "6613":
            return "neurological disease control" not in a
        if n == "18781":
            return "disease state: Sarcoidosis" not in a
        if n == "3189":
            return "Melanoma" in a
        if n == "9476":
            return name == "Leukemia"
        if n == "48558":
            return name == "AML Patient"
        if n in ["19293", "9452"]:
            key = re.search(
                r"patient_(\d+)" if n == "19293" else r"_(\d+)$", title
            ).group(1)
            if key in seen:
                return False
            seen.add(key)
        return True

    return x.loc[:, [include(i) for i in range(len(names))]].astype(float), list(
        x.columns
    )


def prepare_pair(task, maps, known):
    ser, gsm, prof = known
    name, src, ps, tgt, pt = task
    support = refs()[0].index
    row = dict(
        project=name,
        source="GSE" + src,
        target="GSE" + tgt,
        source_platform="GPL" + ps,
        target_platform="GPL" + pt,
    )
    new_ids = set()
    new_profiles = set()
    for side, n, pl in [("src", src, ps), ("tgt", tgt, pt)]:
        if "GSE" + n in ser:
            raise ValueError("reused accession " + n)
        x, ids = read(n, pl)
        hashes = set(history.raw_profiles(x.copy()))
        keys = set(map(history.code, ids))
        if len(keys) != len(ids) or keys & (gsm | new_ids):
            raise ValueError(n + " sample ID overlap")
        if len(hashes) != x.shape[1] or hashes & (prof | new_profiles):
            raise ValueError(n + " profile overlap")
        new_ids.update(keys)
        new_profiles.update(hashes)
        if x.shape[1] < (20 if side == "src" else 18):
            raise ValueError((n, x.shape, "insufficient profiles"))
        if x.dropna().empty:
            raise ValueError(n + " no complete probes")
        a, mode = history.clean(x, pl, maps)
        a = a.loc[a.index.isin(support)].sort_index()
        if len(a) <= 1000 or len(set(cohorts.profiles(a))) != x.shape[1]:
            raise ValueError((n, a.shape, "mapped support"))
        support = a.index
        row[side + "_n"] = a.shape[1]
        row[side + "_genes"] = len(a)
        row[side + "_transform"] = mode
        np.savez_compressed(
            WORK / (name + "_" + side + ".npz"),
            genes=np.array(a.index.tolist()),
            X=a.values,
        )
    ser.update(["GSE" + src, "GSE" + tgt])
    gsm.update(new_ids)
    prof.update(new_profiles)
    return row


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


def rebuild():
    fetch()
    known = inventory()
    maps = maps_for_inputs()
    d = pd.DataFrame([prepare_pair(task, maps, known) for task in studies()])
    pd.testing.assert_frame_equal(d, pd.read_csv(HERE / "results/studies.csv"))
    print(d.to_string(index=False))


if __name__ == "__main__":
    rebuild()
