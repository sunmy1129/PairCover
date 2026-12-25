"""Reproduce three external GEO comparisons using the frozen 18-project model."""

import csv, gzip, hashlib, json, re, sys, os, subprocess, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from extract import (
    ROOT,
    HERE,
    WORK,
    CACHE,
    PROJECTS,
    verify_lock,
    cohorts,
    refs,
    I,
    J,
    BASE,
    EXCHANGE,
    PANEL,
    scores,
    describe,
    fast,
    pd,
    np,
)
from paircover.risk import load, select, predict
from audit_history import code, raw_profiles
from common import load_maps
from panel import platform
from fit import apply, OUT

DATA = Path(os.environ.get("RISK_EXTERNAL", CACHE / "external"))
TASKS = [
    ("GEO_LUAD", "GSE75037", "GPL6884", 83, "GSE40419", 87),
    ("GEO_HCC", "GSE101685", "GPL570", 24, "GSE77314", 50),
    ("GEO_SCLC", "GSE43346", "GPL570", 23, "GSE60052", 79),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    for f, spec in json.loads((HERE / "external_inputs.json").read_text()).items():
        p = DATA / f
        if not p.exists() and "--download" in sys.argv:
            partial = p.with_suffix(p.suffix + ".part")
            while not partial.exists() or partial.stat().st_size < spec["size"]:
                start = partial.stat().st_size if partial.exists() else 0
                end = min(start + 800000, spec["size"])
                b = subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--max-time",
                        "300",
                        "-r",
                        f"{start}-{end - 1}",
                        spec["url"],
                    ],
                    capture_output=True,
                    check=True,
                ).stdout
                if len(b) != end - start:
                    raise ValueError(f"Check byte range {f}")
                with partial.open("ab") as h:
                    h.write(b)
            if digest(partial) != spec["sha256"]:
                raise ValueError(f)
            partial.replace(p)
        if digest(p) != spec["sha256"]:
            raise ValueError(f)


def liver(path):
    # Read only worksheet 5 of the exact published workbook. Numeric/date cells
    # in the symbol column are not silently translated back to gene names.
    with zipfile.ZipFile(path) as arc:
        strings = [
            "".join(s.itertext())
            for s in ET.fromstring(arc.read("xl/sharedStrings.xml"))
        ]
        labels = []
        data = []
        cols = None
        ignored = 0
        with arc.open("xl/worksheets/sheet5.xml") as x:
            for _, row in ET.iterparse(x, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                if cols is None:
                    names = [strings[int(c[0].text)] for c in row]
                    assert names[0] == "gene_short_name" and len(names) == 101
                    samples = [f"S{j}T" for j in range(1, 51)]
                    cols = [names.index(k) for k in samples]
                elif row[0].get("t") != "s" or len(row) != 101:
                    ignored += 1
                else:
                    labels.append(strings[int(row[0][0].text)])
                    data.append(
                        [
                            float(row[j][0].text)
                            if len(row[j]) and row[j].get("t", "n") == "n"
                            else np.nan
                            for j in cols
                        ]
                    )
                row.clear()
    return pd.DataFrame(data, index=labels, columns=samples), ignored


def target(g):
    with gzip.open(DATA / (g[3:] + ".meta.gz"), "rt") as f:
        tab = {
            r[0]: r[1:]
            for r in csv.reader(f, delimiter="\t")
            if len(r) > 1 and r[0].startswith("!Sample_")
        }
    titles = tab["!Sample_title"]
    names = tab["!Sample_source_name_ch1"]
    ids = tab["!Sample_geo_accession"]
    assert len(set(titles)) == len(titles) == len(set(ids))
    skipped = 0
    if g == "GSE77314":
        y, skipped = liver(DATA / (g + ".xlsx"))
        chosen = [
            i
            for i, a in enumerate(tab["!Sample_characteristics_ch1"])
            if a == "diagnosis: Tumor"
        ]
        assert set(titles[i] for i in chosen) == {
            f"Patient {i} Tumor" for i in range(1, 51)
        }
    else:
        y = pd.read_csv(DATA / (g + ".gz"), sep="\t", index_col=0, low_memory=False)
        y.columns = [v.strip().removesuffix(".normal") for v in y.columns]
        assert y.columns.is_unique
        target_name = "Lung cancer cells" if g == "GSE40419" else "tumor"
        chosen = [i for i, a in enumerate(names) if a == target_name]
        y = y[[titles[i] for i in chosen]].astype(float)
    y = y.replace([np.inf, -np.inf], np.nan).dropna()
    y = y.loc[y.index.notna()]
    y.index = y.index.astype(str).str.strip().str.upper()
    y = y.loc[y.index.str.fullmatch(r"[A-Z][A-Z0-9.\-]{1,14}")]
    if g != "GSE60052":
        assert y.values.min() >= 0
        y = np.log2(1 + y)
    y = y.groupby(level=0).median()
    # A nonzero constant can have positive floating-point variance.
    # Range zero is exact and implements the original constant-gene exclusion.
    y = y.loc[np.ptp(y.to_numpy(), axis=1) > 0]
    assert len(set(cohorts.profiles(y))) == len(chosen)
    return y, ids, skipped


def prepare():
    verify_lock()
    fetch()
    old = json.loads((WORK / "exclusions.json").read_text())
    earlier = [
        json.loads((WORK / "ready" / (t[0] + ".json")).read_text()) for t in PROJECTS
    ]
    gsm = set(old["gsm"])
    prof = set(old["expressions"])
    for record in earlier:
        gsm.update(record["gsm"])
        prof.update(record["expressions"])
    seen = (
        set((ROOT / "confirmation/prior_accessions.txt").read_text().splitlines())
        | {p[1] for p in PROJECTS}
        | set(old["series"])
    )
    maps = load_maps()
    maps["GPL6884"] = platform(DATA / "GPL6884.gz")
    rows = []
    for t, g, pl, n, s, m in TASKS:
        assert not {g, s} & seen
        seen.update([g, s])
        a, platform_id, names, info = cohorts.read(
            DATA / (g + ("-GPL570" if g == "GSE43346" else "") + ".gz")
        )
        assert pl == platform_id
        ok = [
            k in ("Lung cancer", "Hepatocellular carcinoma tissue")
            or re.fullmatch("Small cell lung carcinoma_SCLC[0-9]+", k) is not None
            for k in names
        ]
        assert sum(ok) == n
        y, ids, ignored = target(s)
        assert y.shape[1] == m
        for keys in [a.columns, ids]:
            now = set(map(code, keys))
            assert len(now) == len(keys) and not gsm.intersection(now)
            gsm.update(now)
        x = a.loc[:, ok].astype(float)
        raw = set(raw_profiles(x))
        assert len(raw) == n and not prof.intersection(raw)
        prof.update(raw)
        mapping = maps[pl]
        x = (
            x.loc[x.index.intersection(mapping.index)]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        low, hi = np.percentile(x, [0, 99])
        mode = "supplied"
        if hi > 100:
            x = np.arcsinh(x) / np.log(2) if low < 0 else np.log2(1 + x)
            mode = "asinh/log2" if low < 0 else "log2p1"
        x.index = mapping.loc[x.index].values
        x = x.groupby(level=0).median()
        x = x.loc[
            (np.ptp(x.to_numpy(), axis=1) > 0) & x.index.isin(refs()[0].index)
        ].sort_index()
        assert np.all(np.ptp(y.values, axis=1) > 0) and np.all(
            np.ptp(x.values, axis=1) > 0
        )
        assert len(x) > 300 and len(set(cohorts.profiles(x))) == n
        y = y.loc[y.index.intersection(x.index)]
        for side, mat in [("src", x), ("tgt", y)]:
            np.savez(
                CACHE / (t + "_" + side + ".npz"),
                genes=np.array(mat.index.tolist()),
                X=mat.values,
            )
        rows.append(
            dict(
                project=t,
                source=g,
                source_n=n,
                platform=pl,
                transform=mode,
                target=s,
                target_n=m,
                target_scale="supplied_log" if s == "GSE60052" else "log2p1",
                source_genes=len(x),
                common_genes=len(y),
                ignored_excel_rows=ignored,
                prior_gsm_matches=0,
                prior_source_profile_matches=0,
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "external_cohorts.csv", index=False)


def score(i):
    model = load()
    t, g, _, _, s, _ = TASKS[i]
    cohorts.PROCESSED = CACHE
    x, y = (cohorts.read_cache(t, side) for side in ("src", "tgt"))
    bank = [r.loc[x.index].values for r in refs()]
    rng = np.random.default_rng(9906298 + i)
    rows = []
    swaps = []
    for draw in range(20):
        a = x.values[:, rng.permutation(x.shape[1])[:20]]
        take = np.sort(np.argsort(-a.var(1), kind="stable")[:300])
        genes = x.index[take]
        ok = genes.isin(y.index)
        keep = ok[I] & ok[J]
        ev = scores(
            a[take], [r[take] for r in bank], model["fixed_weight"], evaluator=fast
        )
        r, ad, ent, old, f, c = describe(ev, keep)
        chosen = select(predict(model["exchange"], f))
        final = set(r).difference(old[chosen]).union(ent[chosen])
        assert len(final) == 100
        # Only the assay availability mask was used to construct these lists.
        val = abs(np.corrcoef(y.loc[genes[ok]].values))[np.triu_indices(ok.sum(), 1)]
        assert np.isfinite(val).all() and len(val) == keep.sum() >= 2000
        order = np.flatnonzero(keep)[np.argsort(-val, kind="stable")]
        truth = np.zeros(len(I), np.int8)
        truth[order[: len(order) // 20]] = 1
        strict = np.zeros_like(truth)
        strict[order[: len(order) // 100]] = 1
        row = dict(
            project=t,
            series=g,
            group="external",
            draw=draw,
            eligible=int(keep.sum()),
            **dict(zip(PANEL, c, strict=True)),
        )
        for key in BASE:
            idx = np.flatnonzero(keep)[
                np.argsort(-ev[0][key][keep], kind="stable")[:100]
            ]
            row[key] = int(truth[idx].sum())
            row[key + "_strict"] = int(strict[idx].sum())
        row["direct"] = int(truth[list(final)].sum())
        rows.append(row)
        block = pd.DataFrame(f, columns=EXCHANGE)
        block["project"] = t
        block["draw"] = draw
        block["swap"] = np.arange(len(f))
        block["change"] = truth[ent] - truth[old]
        block["strict_change"] = strict[ent] - strict[old]
        swaps.append(block)
    return pd.DataFrame(rows), pd.concat(swaps, ignore_index=True)


def evaluate():
    with ProcessPoolExecutor(3) as executor:
        panels, exchanges = zip(*executor.map(score, range(3)))
    p = pd.concat(panels, ignore_index=True)
    e = pd.concat(exchanges, ignore_index=True)
    d, v = apply(p, e, load())
    assert (d.direct == d.risk).all()
    for name, frame in [
        ("external_panels.csv", p),
        ("external_decisions.csv", d.assign(mode="external")),
        ("external_exchanges.csv.gz", e),
        ("external_predictions.csv.gz", v.assign(mode="external")),
    ]:
        frame.to_csv(
            OUT / name,
            index=False,
            float_format="%.17g",
            compression=dict(method="gzip", mtime=0) if name.endswith(".gz") else None,
        )
    print(
        d.groupby("project")[
            [
                "ridge",
                "adaptive",
                "constant",
                "unprotected",
                "risk",
                "first_k",
                "first_10",
                "ranks_only",
            ]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    prepare()
    if "--prepare-only" not in sys.argv:
        evaluate()
