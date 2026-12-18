"""Post hoc sensitivity. Run with original membership CSV.gz and processed TCGA directory.
No membership column named 'mapped' is used (that field describes the prior GEO target).
"""

from pathlib import Path
import sys, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent


def membership(rows, genes):
    lookup = rows.set_index("gene").modules
    assert not lookup.index.duplicated().any() and set(genes) <= set(lookup.index)
    ids = [{int(q) for q in lookup.loc[g].split("|") if q} for g in genes]
    return np.array([[bool(x & y) for y in ids] for x in ids], dtype=bool)


def components(z, y):
    f = z.mean()
    if not 0 < f < 1:
        return np.array([np.nan] * 3)
    a = np.sqrt(f * (1 - f))
    b = (y[z].mean() - y[~z].mean()) / y.std()
    r = np.corrcoef(z, y)[0, 1]
    np.testing.assert_allclose(r, a * b, atol=1e-11)
    return np.array([r, a, b])


def run(file, targets, save=True):
    fits = pd.read_csv(file, dtype=str, keep_default_na=False)
    scores = pd.read_csv(ROOT / "data/transfer_300.csv").set_index("organ")
    methods = ["Learn", "Hard", "Mean", "signed", "unsigned", "bicor"]
    out = []
    for g, s in scores.iterrows():
        with np.load(Path(targets) / (g + "_300.npz")) as f:
            genes, y = f["genes"], f["y"]
        mag = np.abs(np.corrcoef(y))
        t = fits[(fits.organ == g) & (fits["size"] == "300")]
        matrices = {k: membership(t[t.method == k], genes) for k in methods}
        for group, required in [("all", []), ("core", methods[:3]), ("six", methods)]:
            keep = np.ones(len(genes), bool)
            for k in required:
                keep &= np.diag(matrices[k])
            ix = np.where(keep)[0]
            assert len(ix) > 2
            i, j = (ix[a] for a in np.triu_indices(len(ix), 1))
            v = {k: components(m[i, j], mag[i, j]) for k, m in matrices.items()}
            if not required:
                for k in matrices:
                    np.testing.assert_allclose(v[k][0], s[k], atol=1e-10)
            row = {
                "organ": g,
                "subset": group,
                "genes": len(ix),
                "pairs": len(i),
                **{k: a[0] for k, a in v.items()},
            }
            row["W3"] = max(row[k] for k in methods[3:])
            for k in ["Learn", "Hard", "Mean"]:
                row[k + "_rate"] = matrices[k][i, j].mean()
                row[k + "_separation"] = v[k][2]
            for k in ["Hard", "Mean"]:
                r, a, b = v["Learn"]
                q, c, d = v[k]
                row[k + "_density"] = (a - c) * (b + d) / 2
                row[k + "_contrast"] = (a + c) * (b - d) / 2
                np.testing.assert_allclose(
                    r - q, row[k + "_density"] + row[k + "_contrast"], atol=1e-11
                )
            out.append(row)
    a = pd.DataFrame(out)
    assert len(a) == 18 and np.all(np.isfinite(a.select_dtypes("number")))
    if save:
        a.to_csv(ROOT / "data/common.csv", index=False)
    print(a.groupby("subset").mean(numeric_only=True).round(5).T)
    for k, p in a.groupby("subset"):
        print(
            k,
            p.genes.to_list(),
            (p[["Hard", "Mean", "W3", "signed"]].lt(p.Learn, axis=0)).sum().to_dict(),
        )
    return a


if __name__ == "__main__":
    run(*sys.argv[1:])
