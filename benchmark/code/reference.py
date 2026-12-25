import csv, gzip, json
import numpy as np
import pandas as pd
from pathlib import Path
from hashlib import sha256
from panel import platform


def digest(p):
    with p.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def eligibility(a, src, meta):
    def characteristic(prefix):
        return next(r for r in meta if r[0].lower().startswith(prefix))

    if a == "GSE18520":
        return [t == "papillary serous ovarian adenocarcinoma" for t in src]
    if a == "GSE26193":
        return [
            t == "histological type: Serous"
            for t in characteristic("histological type:")
        ]
    if a == "GSE16515":
        return [t.endswith("-Tumor") for t in src]
    if a == "GSE15471":
        return [t == "sample: tumor" for t in characteristic("sample:")]
    if a in ("GSE16391", "GSE9195"):
        return [True] * len(src)
    if a == "GSE7696":
        return [t == "disease status: GBM" for t in characteristic("disease status:")]
    if a == "GSE4290":
        return [
            t == "Histopathological diagnostic: glioblastoma, grade 4"
            for t in characteristic("histopathological diagnostic:")
        ]
    if a == "GSE43580":
        return [t.startswith("Adenocarcinoma,") for t in src]
    if a == "GSE40791":
        return [t == "lung adenocarcinoma" for t in src]
    raise ValueError(a)


def historical(a, n, cache, mapping, seen, hashes):
    path = cache / (a + ".txt.gz")
    table = json.loads((Path(__file__).resolve().parent / "history.json").read_text())
    if digest(path) != table[a]["sha256"]:
        raise ValueError("Snapshot mismatch " + a)
    attrs = []
    labels = {}
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith(
                (
                    "!Sample_geo_accession",
                    "!Sample_platform_id",
                    "!Sample_source_name_ch1",
                    "!Sample_title",
                    "!Sample_characteristics_ch1",
                )
            ):
                key, *v = next(csv.reader([line], delimiter="\t"))
                if key == "!Sample_characteristics_ch1":
                    attrs.append(v)
                else:
                    labels[key] = v
        raw = pd.read_csv(f, sep="\t", comment="!", index_col=0)
    ids = labels["!Sample_geo_accession"]
    if (
        set(ids) & seen
        or len(set(ids)) != len(ids)
        or ids != raw.columns.tolist()
        or set(labels["!Sample_platform_id"]) != {"GPL570"}
    ):
        raise ValueError("Sample overlap or unexpected platform " + a)
    seen.update(ids)
    keep = np.array(eligibility(a, labels["!Sample_source_name_ch1"], attrs))
    raw = raw.loc[:, keep].astype(float)
    for row in raw.to_numpy().T:
        h = sha256(np.ascontiguousarray(row, dtype="<f8").tobytes()).hexdigest()
        if h in hashes:
            raise ValueError("Duplicated array " + a)
        hashes.add(h)
    df = (
        raw.loc[raw.index.intersection(mapping.index)]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    lo, high = np.percentile(df.to_numpy(), [0, 99])
    transform = "unchanged"
    if high > 100:
        if lo < 0:
            transform = "asinh/log(2)"
            df = np.arcsinh(df) / np.log(2)
        else:
            transform = "log2p1"
            df = np.log2(1 + df)
    df.index = mapping.loc[df.index].to_numpy()
    df = df.groupby(level=0, sort=True).median()
    if a in ("GSE15471", "GSE7696"):
        key = np.array(next(l for l in attrs if l[0].startswith("patient:")))[keep]
        df.columns = [a + "_" + s for s in key]
        df = df.T.groupby(level=0, sort=True).mean().T
    df = df.loc[df.var(axis=1) > 0]
    if df.shape[1] != n or len(df) < 1000 or not np.isfinite(df.values).all():
        raise ValueError(f"{a}: expected {n} units, got {df.shape}")
    return df, dict(
        cohort=a,
        arrays=len(ids),
        included=int(keep.sum()),
        units=n,
        genes=len(df),
        low=lo,
        p99=high,
        transform=transform,
        sha256=table[a]["sha256"],
    )


def bank(raw):
    seen = set()
    hashes = set()
    mapping = platform(raw / "GPL570.annot.gz")
    out = []
    for a, r in json.loads(
        (Path(__file__).resolve().parent / "history.json").read_text()
    ).items():
        x, _ = historical(a, r["samples"], raw, mapping, seen, hashes)
        out.append(x)
    if len(out) != 10:
        raise ValueError("Reference count")
    return out, hashes
