from pathlib import Path
import gzip, csv, hashlib, json
from hashlib import sha256
import pandas as pd
import numpy as np


def platform(p):
    with gzip.open(p, "rt", errors="replace") as f:
        for s in f:
            if s.startswith("!platform_table_begin"):
                break
        header = next(f).lower().strip().split("\t")
        im = header.index("gene symbol")
        pairs = []
        for s in f:
            if s.startswith("!platform_table_end"):
                break
            cells = s.rstrip("\r\n").split("\t")
            symbol = cells[im].strip().upper()
            pairs.append((cells[0], symbol))
        else:
            raise ValueError("Truncated platform table")
    g = pd.Series(dict(pairs))
    return g[g.str.fullmatch(r"[A-Z][A-Z0-9.\-]{1,14}")]


def panel(train, refs, size):
    eligible = train.index
    for r in refs:
        eligible = eligible.intersection(r.index)
    genes = sorted(train.loc[eligible].sort_index().var(axis=1).nlargest(size).index)
    if len(genes) != size:
        raise ValueError("Insufficient training universe")
    return np.asarray(genes), [r.loc[genes].to_numpy(float) for r in [train, *refs]]


def old_eligibility(a, src, attr):
    rule = {
        "GSE63885": "histophatological type of tumor: serous ovarian ca.",
        "GSE14764": "ovarian cancer",
        "GSE62165": "tissue: pancreatic tumor",
        "GSE85916": "pancreatic tumor",
        "GSE62232": "Hepatocellular Carcinoma",
        "GSE45436": "tissue: Tumor",
        "GSE23878": "colon tumour",
        "GSE20916": "tissue: adenocarcinoma",
        "GSE13911": "tumor biopsy",
        "GSE54129": "tissue: gastric cancer tumor",
        "GSE36895": "tissue: Clear-cell renal cell carcinoma (ccRCC) tumor",
        "GSE53757": "tissue: clear cell renal cell carcinoma",
    }[a]
    return np.array(
        [
            rule in t and (a != "GSE45436" or "normal" not in t[0].lower())
            for t in zip(src, *attr, strict=True)
        ]
    )


def eligibility(a, src, attrs, titles):
    if a == "GSE33630":
        return np.array(
            [
                x == "pathological diagnostic: papillary thyroid carcinoma (PTC)"
                for x in attrs[0]
            ]
        )
    if a == "GSE60542":
        return np.array([",Papillary thyroid carcinoma," in x for x in src])
    if a == "GSE46602":
        return np.array(
            [x == "Laser micro dissected prostate tumor tissue" for x in src]
        )
    if a == "GSE17951":
        return np.array(
            [
                t.endswith(": T")
                and bool(p.split(": ")[1])
                and float(p.split(": ")[1]) > 0
                for t, p in zip(attrs[1], attrs[2])
            ]
        )
    if a == "GSE27651":
        return np.array(
            [x == "tissue: high-grade ovarian serous carcinoma" for x in attrs[0]]
        )
    if a == "GSE26712":
        return np.array([x == "Ovarian tumor" for x in src])
    if a == "GSE15605":
        return np.array(
            [x not in ("diagnosis: NORMAL SKIN", "diagnosis: MIS") for x in attrs[2]]
        )
    if a == "GSE7553":
        return np.array(
            [x in ("Primary Melanoma", "Metastatic Melanoma") for x in attrs[1]]
        )
    if a == "GSE15459":
        return np.array(["EXCLUDED" not in x for x in titles])
    if a == "GSE46699":
        return np.array(
            [
                t == "tissue: tumor" and d == "duplicate: no"
                for t, d in zip(attrs[1], attrs[-1])
            ]
        )
    return old_eligibility(a, src, attrs)


def load(a, n, w, platforms, seen, hashes):
    p = w / "inputs" / (a + ".txt.gz")
    attrs = []
    labels = {}
    with gzip.open(p, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith(
                (
                    "!Sample_title",
                    "!Sample_geo_accession",
                    "!Sample_platform_id",
                    "!Sample_source_name_ch1",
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
    (pl,) = set(labels["!Sample_platform_id"])
    if set(ids) & seen or len(set(ids)) != len(ids) or list(raw.columns) != ids:
        raise ValueError(f"Duplicate or reordered samples in {a} {set(ids) & seen}")
    seen.update(ids)
    src = labels["!Sample_source_name_ch1"]
    titles = labels["!Sample_title"]
    keep = eligibility(a, src, attrs, titles)
    raw = raw.loc[:, keep].astype(float)
    for v in raw.to_numpy().T:
        h = sha256(np.ascontiguousarray(v, dtype="<f8").tobytes()).hexdigest()
        if h in hashes:
            raise ValueError("Exact duplicate expression column " + a)
        hashes.add(h)
    symbols = platforms[pl]
    df = (
        raw.loc[raw.index.intersection(symbols.index)]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    lo, p99 = np.percentile(df.values, [0, 99])
    transform = "unchanged"
    if p99 > 100:
        if lo < 0:
            df = np.arcsinh(df) / np.log(2)
            transform = "asinh/log(2)"
        else:
            df = np.log2(1 + df)
            transform = "log2p1"
    df.index = symbols.loc[df.index].to_numpy()
    df = df.groupby(level=0, sort=True).median()
    units = ids.copy()
    if a == "GSE60542":
        units = [v.split("-")[0].rstrip("a") for v in titles]
    if a == "GSE17951":
        units = attrs[0]
    if a in ("GSE60542", "GSE17951"):
        df.columns = np.array(units)[keep]
        df = df.T.groupby(level=0, sort=True).mean().T
    df = df.loc[df.var(axis=1) > 0]
    if df.shape[1] != n or len(df) < 1000 or not np.isfinite(df.values).all():
        raise ValueError((a, df.shape, pl))
    rec = dict(
        cohort=a,
        platform=pl,
        arrays=len(ids),
        kept=n,
        selected_arrays=int(keep.sum()),
        genes=len(df),
        low=lo,
        p99=p99,
        transform=transform,
        sha256=sha256(p.read_bytes()).hexdigest(),
    )
    return df, rec, [(a, g, int(k)) for g, k in zip(ids, keep, strict=True)]
