"""Verify the follow-up directly from serialized module membership, even without raw matrices."""

import sys

from core import (
    BASE,
    ORGS,
    OUT,
    Path,
    absolute,
    agreement,
    digest,
    json,
    np,
    objective,
    pd,
)


def decode(v):
    ids = [[int(k) - 1 for k in s.split("|") if k] for s in v.modules]
    a = np.zeros((len(ids), 1 + max((i for r in ids for i in r), default=-1)), bool)
    for j, i in enumerate(ids):
        a[j, i] = True
    return a


def check(t=None):
    for line in (BASE / "extension.sha256").read_text().splitlines():
        sha, f = line.split("  ", 1)
        assert digest(Path(f)) == sha
    new = json.loads((BASE / "new.json").read_text())
    follow = json.loads((BASE / "resampling.json").read_text())["new"]
    targets = pd.read_csv(OUT / "additional.csv").set_index("organ")
    for g, key in follow.items():
        assert targets.loc[g, "file_sha256"] == new[key]["sha256"]
        if t:
            assert digest(t / (key + ".gz")) == new[key]["sha256"]
    e = pd.read_csv(OUT / "melanoma_exact.csv")
    assert len(e) == 10 and e.observed.sum() == 1
    np.testing.assert_allclose(
        e[e.observed].score.iloc[0],
        pd.read_csv(OUT / "rewired.csv").set_index("organ").loc["melanoma", "learn"],
    )
    for tag, items in [("diagnostic", ORGS), ("followup", list(follow))]:

        def read(k):
            return pd.read_csv(OUT / f"{tag}_{k}.csv")

        trace = read("trace")
        assert len(trace) == 10 * len(items) and trace.valid.between(8, 16).all()
        summary = read("summary")
        d = read("scores")
        splits = read("splits")
        assert len(d) == 8 * len(items) and len(splits) == 13 * len(items)
        for a in read("weights").itertuples():
            assert a.organ not in a.calibration.split("|")
        saved = pd.read_csv(
            OUT / f"{tag}_memberships.csv.gz", keep_default_na=False, dtype=str
        )
        assert not saved.duplicated(["organ", "side", "method", "gene"]).any()
        groups = {
            (g, s, k): (v.gene.tolist(), decode(v))
            for (g, s, k), v in saved.groupby(["organ", "side", "method"])
        }
        for r in splits.itertuples():
            if tag == "diagnostic" and r.split == "no_refs":
                continue
            pre = "" if r.split == "no_refs" else r.split + "_"
            genes, x = groups[(r.organ, pre + "geo", r.method)]
            genes2, y = groups[(r.organ, pre + "tcga", r.method)]
            assert genes == genes2
            checks = agreement(x, y)
            for key in ["mcc", "jaccard", "dual_mcc", "dual_a", "dual_b", "both_dual"]:
                np.testing.assert_allclose(
                    checks[key], getattr(r, key), atol=1e-10, equal_nan=True
                )
        if t:
            for g in items:
                with np.load(t / f"{g}_300.npz") as z:
                    q = absolute(z["y"])
                    ix = z["ix"]
                    target = z["genes"]
                for r in d[d.organ == g].itertuples():
                    if (g, "full", r.method) not in groups:
                        continue
                    genes, m = groups[g, "full", r.method]
                    np.testing.assert_array_equal(np.array(genes)[ix], target)
                    np.testing.assert_allclose(
                        objective(q, m[ix]), r.transfer, atol=1e-10, equal_nan=True
                    )
        for r in summary.itertuples():
            z = d.pivot(index="organ", columns="method", values=r.metric)
            z["best3"] = z[["signed", "unsigned", "bicor"]].max(1, skipna=False)
            delta = (z.Bag - z[r.control]).values
            np.testing.assert_allclose(
                delta.mean(), r.delta, atol=1e-10, equal_nan=True
            )
            assert (delta > 1e-12).sum() == r.wins
        print(
            "Reconstructed",
            tag,
            "measurements and validated",
            len(trace),
            "estimator traces.",
        )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
