"""Study inclusion and overlap screening. Never computes target ranks."""

from common8 import *
from input_pairs import history, cohorts, refs, prev, maps_for_inputs
import input_pairs as prior
import csv, pickle, hashlib, subprocess

# (label, group, accession, platform, accession, platform)
PAIRS = [
    ("Colon", "Colon", "24514", "96", "37364", "570"),
    ("Mammary", "Mammary", "2603", "96", "2990", "96"),
    ("Salivary", "Salivary", "7451", "570", "40611", "570"),
    ("Renal", "Renal", "105261", "10558", "11151", "570"),
    ("Lung", "Lung", "7670", "96", "12667", "570"),
    ("Airway", "Airway", "994", "96", "4302", "570"),
    ("HeadNeck", "HeadNeck", "10300", "570", "41613", "570"),
    ("Thyroid", "Thyroid", "53157", "570", "35570", "570"),
    ("MuscleA", "Muscle", "1786", "96", "25941", "570"),
    ("MuscleB", "Muscle", "6798", "570", "9103", "570"),
    ("Prostate", "Prostate", "55945", "570", "32448", "570"),
    ("Stomach", "Stomach", "13861", "6884", "29272", "96"),
]
DATA = WORK / "data"
DATA.mkdir(parents=True, exist_ok=True)


def selected(n, source, attr):
    if n == "24514":
        return source == "MSI colorectal tumor"
    if n == "37364":
        return (
            "disease state: Colorectal adenocarcinoma" in attr
            or "Stage: Dukes C/D" in attr
        )
    if n == "2603":
        return source == "Primary Breast Cancer"
    if n == "40611":
        return "sicca" not in source.lower()
    if n == "105261":
        return "tissue: Metastatic ccRCC tissue" in attr
    if n == "11151":
        return "renal tumor" in attr
    if n == "7670":
        return "Tumor part of adenocarcinoma" in attr
    if n == "12667":
        return "Pathology: Adenocarcinoma" in attr
    if n == "4302":
        return any(
            "sample type: " + k in attr
            for k in ["Asthmatic at baseline", "Healthy control", "Smoker"]
        )
    if n == "53157":
        return not source.startswith("fresh-frozen normal")
    if n == "35570":
        return source.startswith("PTC,")
    if n == "32448":
        return "tissue: prostate tumor" in attr
    if n == "13861":
        return "gastric adenocarcinoma" in attr
    if n == "29272":
        return source == "tumor tissue"
    return True


def read(n, pl, initial=False):
    raw, label, names, attrs = cohorts.read(DATA / (n + ".gz"))
    assert label == "GPL" + pl, (n, label, pl)
    keep = [selected(n, k, [r[i] for r in attrs]) for i, k in enumerate(names)]
    if not initial:
        if n == "7670":
            keep = [
                ok and "mixture" not in name.lower() for ok, name in zip(keep, names)
            ]
        if n == "53157":
            keep = [ok and "pool" not in name.lower() for ok, name in zip(keep, names)]
        if n == "9103":
            titles = history.metadata(DATA / (n + ".gz"))[0]["title"]
            keep = [
                ok and not any(tag in title for tag in ("(YT2)", "(YS1)", "(OT1)"))
                for ok, title in zip(keep, titles)
            ]
    return raw.loc[:, keep].astype(float), list(raw.columns)


def screen(t, maps, known, save=True, initial=False):
    name, block, a, pa, b, pb = t
    ser, gsm, prof = known
    row = dict(
        project=name,
        block=block,
        first="GSE" + a,
        second="GSE" + b,
        platform_a="GPL" + pa,
        platform_b="GPL" + pb,
    )
    seen = set()
    hashes = set()
    arrays = []
    for side, n, pl in [("a", a, pa), ("b", b, pb)]:
        assert "GSE" + n not in ser, n
        raw, ids = read(n, pl, initial)
        keys = set(map(history.code, ids))
        fp = set(history.raw_profiles(raw.copy()))
        if len(keys) != len(ids) or keys & (gsm | seen):
            raise ValueError(n + " sample ID overlap")
        if len(fp) != raw.shape[1] or fp & (prof | hashes):
            raise ValueError(n + " duplicate profile")
        if raw.shape[1] < 20 or raw.dropna().empty:
            raise ValueError(n + " insufficient samples or no complete probes")
        seen.update(keys)
        hashes.update(fp)
        x, mode = history.clean(raw, pl, maps)
        x = x.loc[x.index.isin(refs()[0].index)].sort_index()
        if len(set(cohorts.profiles(x))) != raw.shape[1]:
            raise ValueError(n + " duplicate mapped profile")
        row["n_" + side] = x.shape[1]
        row["genes_" + side] = len(x)
        row["transform_" + side] = mode
        arrays.append(x)
    row["shared"] = len(arrays[0].index.intersection(arrays[1].index))
    if row["shared"] <= 1000:
        raise ValueError(name + " insufficient mapping")
    if save:
        for side, x in zip(["a", "b"], arrays):
            np.savez_compressed(
                WORK / (("initial_" if initial else "") + name + "_" + side + ".npz"),
                genes=np.array(x.index.tolist()),
                X=x.values,
            )
    ser.update(["GSE" + a, "GSE" + b])
    gsm.update(seen)
    prof.update(hashes)
    return row


def inventory():
    g, s, r = prior.inventory()
    for t in prior.CANDIDATES:
        for n, p in [(t[1], t[2]), (t[3], t[4])]:
            g.add("GSE" + n)
            if t[0] == "Glomeruli":
                continue
            x, ids = prior.read(n, p)
            s.update(map(history.code, ids))
    return g, s, r


def studies():
    return pd.read_csv(HERE / "results/studies.csv").project.tolist()


def download():
    for n, v in json.loads((HERE / "inputs.json").read_text()).items():
        p = DATA / (n + ".gz")
        if "--download" in sys.argv and not p.is_file():
            part = p.with_suffix(".part")
            for _ in range(200):
                start = part.stat().st_size if part.is_file() else 0
                if start == v["size"]:
                    break
                end = min(v["size"], start + 1000000)
                data = subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "5",
                        "--max-time",
                        "90",
                        "-r",
                        f"{start}-{end-1}",
                        v["url"],
                    ],
                    capture_output=True,
                    check=True,
                ).stdout
                if len(data) != end - start:
                    raise ValueError("Bad byte range " + n)
                with part.open("ab") as fp:
                    fp.write(data)
            if prev.digest(part) != v["sha256"]:
                raise ValueError(n)
            part.replace(p)
        if prev.digest(p) != v["sha256"]:
            raise ValueError(n)


if __name__ == "__main__":
    download()
    maps = maps_for_inputs()
    old = inventory()
    roster = [screen(t, maps, old) for t in PAIRS if t[0] in studies()]
    pd.testing.assert_frame_equal(
        pd.DataFrame(roster), pd.read_csv(HERE / "results/studies.csv")
    )
    print(len(roster), "comparisons rebuilt")
