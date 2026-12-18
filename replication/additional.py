"""Construct the three follow-up target panels without reading outcome scores."""

from prepare import tcga, download
from core import BASE, OUT, Path, np, pd, json
from data import old
from panel import load, platform, panel
from reference import bank
from fetch import get, manifest
import sys, gzip


def build(w, t):
    cfg = json.loads((BASE / "resampling.json").read_text())
    targets = json.loads((BASE / "new.json").read_text())
    raw = w / "inputs"
    m = manifest()
    refs, hashes = bank(raw)
    gp = {"GPL570": platform(raw / "GPL570.annot.gz")}
    for pl, name in [("GPL13667", "GPL13667.head.gz"), ("GPL96", "GPL96.annot.gz")]:
        get(raw / name, m[name])
        gp[pl] = platform(raw / name)
    seen = set()
    patients = set()
    for k in json.loads((BASE / "xena.json").read_text()):
        with gzip.open(t / (k + ".gz"), "rt") as f:
            patients.update(s[:12] for s in f.readline().strip().split("\t")[1:])
    data = []
    folder = t / "extra_R"
    folder.mkdir(exist_ok=True)
    for g, key in cfg["new"].items():
        _, s, _, ns, _ = next(r for r in old["pairs"] if r[0] == g)
        assert s == cfg["sources"][g]
        get(raw / (s + ".txt.gz"), m[s + ".txt.gz"])
        x, *_ = load(s, ns, w, gp, seen, hashes)
        genes, X = panel(x, refs, 300)
        f = t / (key + ".gz")
        download(f, targets[key])
        d, ids, record = tcga(f, key)
        assert not ids & patients
        patients.update(ids)
        ix = np.isin(genes, d.index)
        y = d.loc[genes[ix]].to_numpy()
        np.savez(t / f"{g}_300.npz", ix=ix, genes=genes[ix], y=y)
        np.savez(
            t / f"{g}_source.npz", genes=genes, **{f"x{j}": a for j, a in enumerate(X)}
        )
        for label, arr in [("full", X[0]), ("geo", X[0][ix]), ("tcga", y)]:
            np.savetxt(folder / f"{label}_{g}.tsv", arr, delimiter="\t", fmt="%.15g")
        data.append(
            dict(
                organ=g,
                target=key,
                source=s,
                source_n=ns,
                mapped_300=ix.sum(),
                **record,
            )
        )
    pd.DataFrame(data).to_csv(OUT / "additional.csv", index=False)
    print(pd.DataFrame(data).iloc[:, :7])


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
