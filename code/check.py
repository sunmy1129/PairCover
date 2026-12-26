"""Recompute reported contrasts and inspect primary outputs. No dependence on the author kit."""

from pathlib import Path
import hashlib, sys, json, tomllib
from zipfile import ZipFile
import numpy as np
import pandas as pd
from data import out, spec
from train import load, path
from evaluate import groups
from fetch import manifest
from extra import binary_ap


def read(k):
    return pd.read_csv(out / (k + ".csv"))


def check(w=None):
    if not __debug__:
        raise RuntimeError("Run without -O")
    for line in Path("code/freeze.sha256").read_text().splitlines():
        h, f = line.split("  ", 1)
        if w and f in ("results/weights.csv", "results/contrast_moments.npz"):
            continue
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    wheel = Path(f"packages/paircover-{version}-py3-none-any.whl")
    if wheel.exists():
        with ZipFile(wheel) as z:
            for p in Path("paircover").glob("*.py"):
                assert p.read_bytes() == z.read(str(p)), p
            for size in ["300", "1000"]:
                np.testing.assert_allclose(
                    json.loads(z.read("paircover/weights.json"))["weights"][size],
                    json.loads(Path("paircover/weights.json").read_text())["weights"][
                        size
                    ],
                    atol=1e-10,
                )
    if w:
        for f, r in manifest().items():
            assert (
                hashlib.sha256((w / "inputs" / f).read_bytes()).hexdigest()
                == r["sha256"]
            ), f
    assert len(read("simulation")) == 360
    a = read("arrays")
    c = read("cohorts")
    assert (
        a.array.is_unique
        and len(c) == 12
        and a.included.sum() == c.selected_arrays.sum()
    )
    prior = set(Path("code/development_ids.txt").read_text().splitlines()) | set(
        pd.read_csv("code/previous_samples.csv").array
    )
    assert not prior & set(a[~a.cohort.isin(["GSE13911", "GSE36895"])].array)
    for r in read("weights").itertuples():
        assert r.organ not in r.calibration.split("|")
    s = read("scores")
    d = read("contrasts")
    summary = read("summary")
    for g, x, y, ns, nt in spec["pairs"]:
        for acc, n in [(x, ns), (y, nt)]:
            assert c.set_index("cohort").loc[acc, "kept"] == n
        for n in (300, 1000):
            z = s[(s.organ == g) & (s["size"] == n)].set_index("method").score
            sub = d[(d.organ == g) & (d["size"] == n)].set_index("comparison")
            assert len(z) == len(set(z.index))
            for name, variants in groups(n).items():
                np.testing.assert_allclose(
                    sub.loc[name, "baseline"], z.loc[variants].max(), atol=1e-12
                )
                assert sub.loc[name, "defined"] == z.loc[variants].notna().sum()
            if w:
                with np.load(path(w, g, n).with_suffix(".target.npz")) as f:
                    ix = f["ix"]
                    target = f["y"]
                u = np.triu_indices(len(target), 1)
                truth = np.abs(np.corrcoef(target))[u]
                for name, cover in load(w, g, n).items():
                    m = cover[ix].astype(np.float32)
                    v = (m @ m.T)[u] > 0
                    value = (
                        np.corrcoef(v, truth)[0, 1] if 0 < v.sum() < len(v) else np.nan
                    )
                    np.testing.assert_allclose(
                        value, z[name], atol=1e-10, equal_nan=True
                    )
    np.testing.assert_allclose(
        d.delta, d.score - d.baseline, atol=1e-11, equal_nan=True
    )
    ok = d.grouping.notna()
    np.testing.assert_allclose(
        d.loc[ok, "delta"], (d.grouping + d.coverage_change)[ok], atol=1e-11
    )
    for r in summary.itertuples():
        u = d[(d["size"] == r.size) & (d.comparison == r.comparison)]
        assert len(u) == 6 and r.wins == (u.delta > 1e-12).sum()
        np.testing.assert_allclose(
            r.delta, u.delta.values.mean(), atol=1e-11, equal_nan=True
        )
        assert r.gate == bool(
            r.complete and r.wins >= 4 and r.delta > 0 and r.mean4 > 0
        )
    p = read("molecular")
    assert (p.groupby(["organ", "subset", "rate"]).budget.nunique() == 1).all()
    assert (p.hits <= p.budget).all() and (p.hits <= p.known).all()
    np.testing.assert_allclose(
        p.precision, (p.hits / p.budget).where(p.known > 0), atol=1e-12, equal_nan=True
    )
    h = read("huri")
    assert len(h) == 2 * len(s[s["size"] == 1000])
    for r in h.itertuples():
        np.testing.assert_allclose(
            r.ap, binary_ap(r.hits, r.within, r.known, r.n), atol=1e-12
        )
        np.testing.assert_allclose(r.lift, r.ap * r.n / r.known, atol=1e-12)
    assert (h.groupby(["organ", "subset"]).n.nunique() == 1).all()
    assert (h.groupby(["organ", "subset"]).known.nunique() == 1).all()
    z = read("secondary")
    assert len(z) == 24
    for r in z.itertuples():
        if r.endpoint == "edge_f1":
            a = s[(s["size"] == r.size) & (s.organ == r.organ)].set_index("method").f1
        else:
            a = (
                h[(h.organ == r.organ) & (h.subset == r.endpoint.split("_")[1])]
                .set_index("method")
                .lift
            )
        for key in ["best3", "bestAll"]:
            np.testing.assert_allclose(
                getattr(r, key), a.loc[groups(r.size)[key]].max()
            )
        for key in ["Learn", "Mean"]:
            np.testing.assert_allclose(getattr(r, key), a[key])
    assert np.allclose(
        read("attribution").delta,
        read("attribution").grouping + read("attribution").coverage_change,
    )
    # Paired selection draws must use the same panel and denominator.
    filt = pd.read_csv(out / "filter_draws.csv.gz")
    assert len(filt) == 252 and set(filt.draw) == set(range(21))
    for _, r in filt.groupby(["organ", "draw"]):
        assert len(r) == 2 and set(r.method) == {"Learn", "signed"}
        assert len(set(r.genes.iloc[0].split("|"))) == 300
        assert r.genes.nunique() == r.universe.nunique() == r.retained.nunique() == 1
    panels = pd.read_csv(out / "memberships.csv.gz", keep_default_na=False)
    for g, rows in filt.groupby("organ"):
        base = panels[(panels.organ == g) & (panels.method == "Learn")]
        universe = base[base["size"] == 1000]
        assert (
            rows.universe.nunique() == 1
            and rows.universe.iloc[0] == universe.mapped.sum()
        )
        assert set(rows[rows.draw == 0].genes.iloc[0].split("|")) == set(
            base[base["size"] == 300].gene
        )
        for r in rows.itertuples():
            genes = set(r.genes.split("|"))
            assert genes.issubset(set(universe.gene))
            assert r.retained == len(genes & set(universe[universe.mapped == 1].gene))
    agg = read("filter_effects").set_index("organ").sort_index()
    for method in ["Learn", "signed"]:
        v = (
            filt[filt.method == method]
            .pivot(index="organ", columns="draw", values="score")
            .sort_index()
        )
        np.testing.assert_allclose(
            agg[method + "_random"], v.loc[:, 1:].values.mean(1), equal_nan=True
        )
        np.testing.assert_allclose(agg[method + "_top"], v[0], equal_nan=True)
        np.testing.assert_allclose(
            agg["selection_" + method.lower()],
            agg[method + "_top"] - agg[method + "_random"],
            equal_nan=True,
        )
    np.testing.assert_allclose(
        agg.interaction,
        agg.selection_learn - agg.selection_signed,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        agg.interaction, agg.method_top - agg.method_random, atol=1e-12, equal_nan=True
    )
    panel = read("ranked")
    assert not panel.duplicated(["organ", "method", "a", "b"]).any()
    assert (panel.a < panel.b).all()
    print(
        len(s),
        "fit scores,",
        len(d),
        "contrasts,",
        len(p),
        "fixed-budget rows,",
        len(c),
        "accessions. Passed.",
    )
    if w:
        print(
            "Verified input snapshots and reconstructed transfer scores directly from target profiles and binary covers."
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
