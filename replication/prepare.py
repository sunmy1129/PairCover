"""Build the six independent target panels. No test score is available to any fit."""

from core import BASE, OUT, STUDIES, Path, np, pd, json, freeze, digest, source
from fetch import manifest, get
from data import spec
from panel import platform, panel, load
from reference import bank
import subprocess, sys, gzip


def restore(w):
    raw = w / "inputs"
    raw.mkdir(parents=True, exist_ok=True)
    table = manifest()
    cohorts = list(json.loads(Path("code/history.json").read_text())) + [
        entry[1] for entry in spec["pairs"]
    ]
    for key in ["GPL570.annot.gz"] + [a + ".txt.gz" for a in cohorts]:
        get(raw / key, table[key])
    refs, hashes = bank(raw)
    names = {"GPL570": platform(raw / "GPL570.annot.gz")}
    seen = set()
    for g, s, _, ns, _ in spec["pairs"]:
        x, _, _ = load(s, ns, w, names, seen, hashes)
        (w / g).mkdir(exist_ok=True)
        for n in (300, 1000):
            genes, X = panel(x, refs, n)
            np.savez(
                w / g / f"forward_{n}_{g}.npz",
                genes=genes,
                **{f"x{j}": mat for j, mat in enumerate(X)},
            )
    print("Source panels rebuilt from GEO.", flush=True)


def download(dest, r):
    if not dest.is_file():
        p = dest.with_suffix(".partial")
        for _ in range(12):
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "240",
                    "--connect-timeout",
                    "20",
                    "-C",
                    "-",
                    "-o",
                    str(p),
                    r["url"],
                ]
            )
            if p.exists() and p.stat().st_size >= r["size"]:
                break
        if not p.exists() or digest(p) != r["sha256"]:
            raise ValueError("Unavailable or changed snapshot " + dest.name)
        p.replace(dest)
    if digest(dest) != r["sha256"]:
        raise ValueError("Input changed " + dest.name)


def tcga(dest, key):
    with gzip.open(dest, "rt") as f:
        labels = f.readline().strip().split("\t")[1:]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate sample column")
    codes = {"01", "06"} if key == "SKCM" else {"01"}
    ids = {}
    for col in sorted(labels):
        fields = col.split("-")
        if len(fields) != 4 or fields[0] != "TCGA":
            raise ValueError("Invalid sample barcode")
        if fields[3] in codes:
            ids.setdefault("-".join(fields[:3]), col)
    keep = list(ids.values())
    d = pd.read_csv(
        dest,
        sep="\t",
        index_col=0,
        keep_default_na=False,
        na_values=["NA", "NaN", "null", ""],
        low_memory=False,
    )
    d = d[keep].astype(float)
    d = d[~d.index.isna()]
    d.index = d.index.astype(str).str.strip().str.upper()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d.groupby(level=0).median()
    d = d[d.var(axis=1) > 0]
    assert d.shape[1] >= 20 and np.isfinite(d.values).all()
    return (
        d,
        set(ids),
        dict(
            columns=len(labels),
            participants=len(ids),
            primary=sum(x.endswith("-01") for x in keep),
            metastatic=sum(x.endswith("-06") for x in keep),
            eligible_genes=len(d),
            file_sha256=digest(dest),
        ),
    )


def main(w, t):
    freeze()
    t.mkdir(parents=True, exist_ok=True)
    targets = json.loads((BASE / "xena.json").read_text())
    seen = set()
    summary = []
    (t / "wgcna").mkdir(exist_ok=True)
    for g, key in STUDIES.items():
        file = t / (key + ".gz")
        download(file, targets[key])
        d, ids, record = tcga(file, key)
        if seen & ids:
            raise ValueError("TCGA participant shared across cancers")
        seen.update(ids)
        for n in [300, 1000]:
            genes, x = source(w, g, n)
            ix = np.isin(genes, d.index)
            row = d.loc[genes[ix]]
            y = row.to_numpy()
            assert len(y) > 10
            record[f"mapped_{n}"] = int(ix.sum())
            primary = np.array([s.endswith("-01") for s in row.columns])
            np.savez(t / f"{g}_{n}.npz", genes=genes[ix], ix=ix, y=y, primary=primary)
            if n == 300:
                for name, data in [("geo", x[0][ix]), ("tcga", y)]:
                    np.savetxt(
                        t / "wgcna" / f"{name}_{g}.tsv",
                        data,
                        delimiter="\t",
                        fmt="%.15g",
                    )
        summary.append(dict(organ=g, target=key, **record))
        print(
            g,
            record["participants"],
            record["mapped_300"],
            record["mapped_1000"],
            flush=True,
        )
    pd.DataFrame(summary).to_csv(OUT / "targets.csv", index=False)


if __name__ == "__main__":
    freeze()
    if sys.argv[1] == "geo":
        restore(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[2]), Path(sys.argv[3]))
