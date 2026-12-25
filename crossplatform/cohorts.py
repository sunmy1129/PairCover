"""Checksummed public matrices only. Local cache omits all individual identifiers."""

import csv, gzip, hashlib, sys, tarfile, subprocess
from shared import HERE, WORK, REPO, np, pd, json, save, refs
from reference import digest
from common import RAW, load_maps, history_inputs, verify_inputs
from series import selection
from panel import platform

TASKS = json.loads((HERE / "cohorts.json").read_text())
DATA = WORK / "raw"
PROCESSED = WORK / "processed"


def read(path):
    meta = {}
    attrs = []
    with gzip.open(path, "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith(
                (
                    "!Sample_geo_accession",
                    "!Sample_platform_id",
                    "!Sample_source_name_ch1",
                    "!Sample_characteristics_ch1",
                )
            ):
                key, *fields = next(csv.reader([line], delimiter="\t"))
                if key == "!Sample_characteristics_ch1":
                    attrs.append(fields)
                else:
                    meta[key] = fields
        expr = pd.read_csv(h, sep="\t", comment="!", index_col=0)
    if (
        list(expr.columns) != meta["!Sample_geo_accession"]
        or not expr.columns.is_unique
    ):
        raise ValueError(path.name)
    names = meta["!Sample_source_name_ch1"]
    (label,) = set(meta["!Sample_platform_id"])
    return expr, label, names, attrs


def select(t, names, attrs):
    checks = {
        "ACC": lambda s, a: s == "Adrenocortical Carcinoma",
        "CESC": lambda s, a: (
            "frank carcinoma" in a
            and s == "invasive squamous cell carcinoma of the cervix"
        ),
        "ESCA": lambda s, a: "tissue: esophageal squamous cell carcinoma (ESCC)" in a,
        "HNSC": lambda s, a: s == "Head and neck cancer",
        "UCEC": lambda s, a: (
            "histology: endometrioid" in a or "histology: papillary serous" in a
        ),
        "GBM": lambda s, a: s == "brain tumor (glioblastoma)",
        "LUAD": lambda s, a: "disease_state: Lung Adenocarcinoma" in a,
        "DLBC": lambda s, a: (
            "Clinical info: Submitting diagnosis: DLBCL" in a
            and "Individual: NA" not in a
        ),
    }
    if t in ("BRCA", "BLCA", "LAML", "LUSC"):
        return np.ones(len(names), bool)
    return np.array([checks[t](s, a) for s, a in zip(names, zip(*attrs), strict=True)])


def profiles(df):
    return [
        hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()
        for a in df.to_numpy().T
    ]


def development():
    ids = set()
    cols = set()
    inputs = history_inputs()
    for key in ("external", "additional", "holdout"):
        inputs.update(json.loads((REPO / f"benchmark/code/{key}.json").read_text()))
    verify_inputs(inputs)
    for key in sorted(inputs):
        if not key.startswith("GSE"):
            continue
        d, _, names, attrs = read(RAW / key)
        if key == "GSE50161.txt.gz":
            d = d.loc[:, selection("GSE50161", names, attrs)]
        ids.update(d.columns)
        cols.update(profiles(d))
    return ids, cols


def geo_task(t, g, n, maps, seen, hashes):
    d, label, names, attrs = read(DATA / (g + ".gz"))
    chosen = select(t, names, attrs)
    selected = d.loc[:, chosen].astype(float)
    if selected.shape[1] != n:
        raise ValueError((g, selected.shape, n))
    cols = profiles(selected)
    n_id = len(seen.intersection(selected.columns))
    n_exact = len(hashes.intersection(cols))
    duplicates = n - len(set(cols))
    if n_id or n_exact or duplicates:
        raise ValueError((g, "duplicate columns", n_id, n_exact, duplicates))
    seen.update(selected.columns)
    hashes.update(cols)
    mapping = maps[label]
    selected.index = selected.index.astype(str)
    x = (
        selected.loc[selected.index.intersection(mapping.index)]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    lo, hi = np.percentile(x.to_numpy(), [0, 99])
    transform = "supplied"
    if hi > 100:
        x = np.arcsinh(x) / np.log(2) if lo < 0 else np.log2(1 + x)
        transform = "asinh/log2" if lo < 0 else "log2p1"
    x.index = mapping.loc[x.index].values
    x = x.groupby(level=0).median()
    x = x.loc[(x.var(axis=1) > 0) & x.index.isin(refs()[0].index)].sort_index()
    return x, dict(
        platform=label,
        raw_arrays=d.shape[1],
        used=n,
        transform=transform,
        source_genes=len(x),
        repeated_id=n_id,
        repeated_profile=n_exact,
        within_duplicates=duplicates,
    )


def broad(t, people):
    with tarfile.open(DATA / (t + ".tar.gz"), "r:gz") as ar:
        members = [
            m
            for m in ar
            if m.isfile() and m.name.endswith("RSEM_genes_normalized__data.data.txt")
        ]
        if len(members) != 1:
            raise ValueError("Expected a single RSEM matrix")
        with ar.extractfile(members[0]) as f:
            d = pd.read_csv(
                f,
                sep="\t",
                index_col=0,
                skiprows=[1],
                keep_default_na=False,
                na_values=["NA", "NaN", "null", ""],
                low_memory=False,
            )
    keep = {}
    for sample in sorted(d.columns):
        if not sample.startswith("TCGA-"):
            raise ValueError(t)
        if sample[13:15] == "01":
            keep.setdefault(sample[:12], sample)
    if set(keep) & people:
        raise ValueError("repeated participant " + t)
    people.update(keep)
    x = d[list(keep.values())].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    symbols = x.index.str.split("|", regex=False).str[0].str.upper().str.strip()
    x.index = symbols
    x = x.loc[~x.index.isin(["?", ""])]
    if (x.to_numpy() < 0).any():
        raise ValueError("Negative counts")
    x = np.log2(1 + x).groupby(level=0).median()
    x = x.loc[x.var(axis=1) > 0]
    if x.shape[1] < 20 or len(set(profiles(x))) != x.shape[1]:
        raise ValueError(t)
    return x


def tcga(t, people):
    d = pd.read_csv(
        DATA / (t + ".gz"),
        sep="\t",
        index_col=0,
        keep_default_na=False,
        na_values=["NA", "NaN", "null", ""],
        low_memory=False,
    )
    codes = {"03", "09"} if t == "LAML" else {"01"}
    keep = {}
    for sample in sorted(d.columns):
        parts = sample.split("-")
        if len(parts) != 4 or parts[0] != "TCGA":
            raise ValueError(t)
        if parts[-1] in codes:
            keep.setdefault("-".join(parts[:3]), sample)
    if set(keep) & people:
        raise ValueError("repeated participant " + t)
    people.update(keep)
    x = d[list(keep.values())].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    x = x[~x.index.isna()]
    x.index = x.index.astype(str).str.upper().str.strip()
    x = x.groupby(level=0).median()
    x = x.loc[x.var(axis=1) > 0]
    if x.shape[1] < 20 or len(set(profiles(x))) != x.shape[1]:
        raise ValueError(t)
    return x


def cache(path, x):
    np.savez(PROCESSED / path, X=x.to_numpy(), genes=np.array(x.index.to_list()))


def read_cache(t, side):
    with np.load(PROCESSED / f"{t}_{side}.npz", allow_pickle=False) as z:
        return pd.DataFrame(z["X"], index=z["genes"])


def main():
    DATA.mkdir(exist_ok=True)
    PROCESSED.mkdir(exist_ok=True)
    manifest = json.loads((HERE / "inputs.json").read_text())
    if "--download" in sys.argv:
        for name, row in manifest.items():
            dst = DATA / name
            if dst.exists():
                continue
            partial = DATA / (name + ".partial")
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
                    str(partial),
                    row["url"],
                ],
                check=True,
            )
            if digest(partial) != row["sha256"]:
                raise ValueError("Changed input " + name)
            partial.replace(dst)
    for name, row in manifest.items():
        if digest(DATA / name) != row["sha256"]:
            raise ValueError(name)
    maps = load_maps()
    maps["GPL6480"] = platform(DATA / "GPL6480.annot.gz")
    people = set()
    seen, hashes = development()
    print("checked development inputs", len(seen), flush=True)
    rows = []
    for group, t, g, n in TASKS:
        src, meta = geo_task(t, g, n, maps, seen, hashes)
        tgt = broad(t, people) if group == "new" else tcga(t, people)
        # Restrict the target only, after source construction.
        tgt = tgt.loc[tgt.index.intersection(src.index)]
        cache(t + "_src.npz", src)
        cache(t + "_tgt.npz", tgt)
        rows.append(
            dict(
                group=group,
                project=t,
                accession=g,
                **meta,
                target_n=tgt.shape[1],
                common_genes=len(tgt),
            )
        )
        print(t, src.shape, tgt.shape, flush=True)
        del src, tgt
    save(pd.DataFrame(rows), "cohorts")


if __name__ == "__main__":
    main()
