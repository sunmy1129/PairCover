"""Verify source freezes and reconstruct scores and counts independently of plotting."""

import sys

from core import (
    BASE,
    ORGS,
    OUT,
    STUDIES,
    Path,
    digest,
    freeze,
    groups,
    json,
    masks,
    np,
    old,
    pd,
    source,
)


def read(file):
    return pd.read_csv(OUT / (file + ".csv"))


def check(w=None, t=None):
    if not __debug__:
        raise ValueError("Run without optimization")
    freeze()
    for line in (BASE / "analysis.sha256").read_text().splitlines():
        sha, f = line.split("  ", 1)
        if t and f.endswith(".csv.gz"):
            continue
        assert digest(Path(f)) == sha, f
    d = old()
    data = read("transport")
    targets = read("targets").set_index("organ")
    expected = json.loads((BASE / "xena.json").read_text())
    assert len(data) == len(data.drop_duplicates(["size", "organ", "method"]))
    assert set(targets.index) == set(ORGS)
    for g in ORGS:
        key = STUDIES[g]
        assert targets.loc[g, "file_sha256"] == expected[key]["sha256"]
        if t:
            assert digest(t / (key + ".gz")) == expected[key]["sha256"]
    for size in [300, 1000]:
        m = read(f"transfer_{size}").set_index("organ").loc[ORGS]
        for g in ORGS:
            b = data[(data.organ == g) & (data["size"] == size)].set_index("method")
            np.testing.assert_allclose(
                m.loc[g, b.index], b.score, atol=1e-10, equal_nan=True
            )
            for k, ids in groups(size).items():
                np.testing.assert_allclose(
                    m.loc[g, k], b.loc[ids].score.max(), atol=1e-10, equal_nan=True
                )
            if w and t:
                genes, _ = source(w, g, size)
                covers = masks(d, g, size, genes)
                if size == 300:
                    with np.load(t / f"{g}_controls.npz") as f:
                        covers.update(dict(f))
                with np.load(t / f"{g}_{size}.npz") as z:
                    ix = z["ix"]
                    y = z["y"]
                ij = np.triu_indices(len(y), 1)
                actual = abs(np.corrcoef(y)[ij])
                for label, h in covers.items():
                    u = h[ix].astype(float)
                    v = (u @ u.T)[ij] > 0
                    q = (
                        np.corrcoef(actual, v)[0, 1]
                        if v.any() and not v.all()
                        else np.nan
                    )
                    np.testing.assert_allclose(
                        m.loc[g, label], q, atol=1e-10, equal_nan=True
                    )
        for r in read("transfer_summary").itertuples():
            if r.endpoint != size:
                continue
            delta = (m.Learn - m[r.against]).values
            assert r.wins == int((delta > 1e-12).sum())
            np.testing.assert_allclose(
                r.delta, delta.mean(), atol=1e-11, equal_nan=True
            )
    raw = read("refit_runs")
    assert len(raw) == 66
    for r in raw.itertuples():
        n = r.genes * (r.genes - 1) // 2
        a, b, c = r.positive_a, r.positive_b, r.positive_both
        den = np.sqrt(float(a) * b * (n - a) * (n - b))
        np.testing.assert_allclose(
            r.mcc,
            (c * n - a * b) / den if den > 0 else np.nan,
            atol=1e-10,
            equal_nan=True,
        )
    for metric in ["mcc", "dual_mcc", "jaccard"]:
        x = (
            raw.groupby(["organ", "method"])[metric]
            .agg(lambda v: v.values.mean())
            .unstack()
        )
        reported = read("refit_" + metric).set_index("organ")
        np.testing.assert_allclose(
            x, reported.loc[x.index, x.columns], atol=1e-10, equal_nan=True
        )
    nulls = read("swaps")
    assert (nulls.groupby("organ").size() == 199).all()
    for r in read("rewired").itertuples():
        z = nulls[nulls.organ == r.organ]
        np.testing.assert_allclose(r.delta, r.learn - z.score.mean(), atol=1e-10)
        assert z.changed.mean() > 0
    specificity = read("specificity")
    assert len(specificity) == 6 * 6 * 5
    assert (specificity.groupby("organ").genes.nunique() == 1).all()
    print(
        "Verified",
        len(data),
        "transport scores,",
        len(raw),
        "reconstruction rows,",
        len(nulls),
        "rewires and",
        len(specificity),
        "matched or mismatched comparisons.",
    )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
