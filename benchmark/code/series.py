"""Read the locked public GEO Series Matrix versions. No clinical fields are exported."""

import csv, gzip, hashlib
from common import np, pd, ROOT, RAW


def series_url(g):
    return (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/"
        + g[:-3]
        + "nnn/"
        + g
        + "/matrix/"
        + g
        + "_series_matrix.txt.gz"
    )


def selection(k, src, attrs):
    if k in {"GSE15852", "GSE6008", "GSE50161"}:
        label = {
            "GSE15852": "breast tumor tissue",
            "GSE6008": "Ovarian_Tumor",
            "GSE50161": "brain tumor (medulloblastoma)",
        }[k]
        return np.array([s == label for s in src])
    exact = {
        "GSE3744": "breast tumor",
        "GSE43378": "pathological diagnosis: GBM",
        "GSE4475": "Morphologic.diagnosis : DLBCL",
        "GSE102079": "tissue: Liver cancer, tumorous tissue",
    }
    if k in exact:
        return np.array([exact[k] in a for a in zip(*attrs)])
    if k == "GSE6477":
        return np.array(
            [
                t
                == "CD138 selected bone marrow plasma cells from newly diagnosed myeloma."
                for t in src
            ]
        )
    if k == "GSE13591":
        return np.array(
            [
                any(s in {f"sample type: TC{i}" for i in range(1, 6)} for s in a)
                for a in zip(*attrs)
            ]
        )
    if k == "GSE12195":
        return np.array([t == "DLBCL frozen biopsy" for t in src])
    if k not in {
        "GSE23988",
        "GSE3149",
        "GSE12992",
        "GSE11121",
        "GSE14827",
        "GSE16091",
        "GSE22377",
        "GSE34942",
        "GSE26906",
        "GSE27854",
        "GSE35896",
        "GSE12945",
        "GSE51062",
        "GSE57303",
        "GSE62254",
        "GSE9843",
        "GSE10327",
        "GSE37418",
    }:
        raise ValueError(k)
    return np.ones(len(src), bool)


def load_external(g, expected, maps, seen, hashes):
    path = RAW / (g + ".txt.gz")
    attrs = []
    data = {}
    with gzip.open(path, "rt", errors="replace") as h:
        for l in h:
            if l.startswith("!series_matrix_table_begin"):
                break
            if l.startswith(
                (
                    "!Sample_source_name_ch1",
                    "!Sample_geo_accession",
                    "!Sample_platform_id",
                    "!Sample_characteristics_ch1",
                )
            ):
                key, *vs = next(csv.reader([l], delimiter="\t"))
                if key == "!Sample_characteristics_ch1":
                    attrs.append(vs)
                else:
                    data[key] = vs
        raw = pd.read_csv(h, sep="\t", index_col=0, comment="!")
    ids = data["!Sample_geo_accession"]
    if list(raw.columns) != ids or len(set(ids)) != len(ids):
        raise ValueError(g + " ID error")
    md = data["!Sample_platform_id"]
    if len(set(md)) != 1:
        raise ValueError(g + " multiple platforms")
    chosen = selection(g, data["!Sample_source_name_ch1"], attrs)
    if chosen.sum() != expected:
        raise ValueError((g, "group selection mismatch", chosen.sum(), expected))
    cols = [
        hashlib.sha256(np.ascontiguousarray(row, dtype="<f8").tobytes()).hexdigest()
        for row in raw.values.T
    ]
    gsm = len(seen.intersection(ids))
    cross = len(hashes.intersection(cols))
    within = len(cols) - len(set(cols))
    if g == "GSE3149":
        if within != 2:
            raise ValueError("GSE3149 fingerprint audit changed")
        chosen &= ~pd.Index(cols).duplicated()
    seen.update(ids)
    hashes.update(cols)
    m = maps[md[0]]
    raw.index = raw.index.astype(str)
    x = (
        raw.loc[raw.index.intersection(m.index), chosen]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .astype(float)
    )
    low, q99 = np.percentile(x.values, [0, 99])
    trans = "as supplied"
    if q99 > 100:
        trans = "asinh/log(2)" if low < 0 else "log2(1+x)"
        x = np.arcsinh(x) / np.log(2) if low < 0 else np.log2(x + 1)
    x.index = m.loc[x.index].values
    x = x.groupby(level=0).median()
    x = x.loc[x.var(axis=1) > 0]
    if len(x) < 1000:
        raise ValueError((g, "too few genes", len(x)))
    meta = dict(
        accession=g,
        platform=md[0],
        arrays=len(ids),
        retained=int(chosen.sum()),
        genes=len(x),
        transform=trans,
        prior_id_matches=gsm,
        prior_exact_matches=cross,
        within_exact_matches=within,
    )
    return x, meta


def load_prior():
    return tuple(
        set((ROOT / "code" / n).read_text().splitlines())
        for n in ["prior_gsm.txt", "prior_columns.txt"]
    )
