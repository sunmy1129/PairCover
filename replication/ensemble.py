"""Separate first-six diagnostics and three new targets. No collection of outcomes in model fitting."""

from core import (
    OUT,
    BASE,
    ORGS,
    Path,
    json,
    source,
    save_rows,
    csvzip,
    np,
    pd,
    agreement,
    categories,
    objective,
    absolute,
    R1,
    R2,
    WCOLS,
    weights,
    masks,
    old,
)
from paircover.predict import calibrate, FEATURES
from develop import organs
from stability import ensemble
from concurrent.futures import ProcessPoolExecutor
import os, sys

NEW = json.loads((BASE / "resampling.json").read_text())["new"]
METHODS = ["Bag", "BagHard", "Learn", "Hard", "Mean"]
SIDES = ["full", "AB_geo", "AB_tcga", "BA_geo", "BA_tcga"]


def coefficient(g):
    with np.load("results/contrast_moments.npz") as data:
        b = calibrate([data[f"{h}_300"] for h in organs if h != g], eta=0)
    if g in ORGS:
        np.testing.assert_allclose(b, weights(g), atol=1e-12)
        return weights(g)
    return b


def matrices(w, t, g):
    if g in ORGS:
        return source(w, g, 300)
    with np.load(t / f"{g}_source.npz") as f:
        return f["genes"], [f[f"x{i}"] for i in range(11)]


def fit(item):
    w, t, g, side = item
    genes, x = matrices(w, t, g)
    if side == "full":
        main = x[0]
        refs = x[1:]
    else:
        side_id, which = side.split("_")
        with np.load(t / f"{g}_300.npz") as z:
            ix = z["ix"]
            main = x[0][ix] if which == "geo" else z["y"]
            genes = genes[ix]
        ref = R1 if (side_id == "AB") == (which == "geo") else R2
        refs = [x[i][ix] for i in ref]
    seed = 33813 + 100 * ([*ORGS, *NEW].index(g)) + SIDES.index(side)
    m, audit = ensemble(main, refs, coefficient(g), seed)
    if side == "full" and g in ORGS:
        d = masks(old(), g, 300, genes)
        for k in ["Learn", "Hard", "Mean"]:
            np.testing.assert_array_equal(d[k], m[k])
    np.savez(t / "consensus" / f"{g}_{side}.npz", **m)
    print(g, side, flush=True)
    return [
        dict(organ=g, side=side, method=k, seed=seed, **rec) for k, rec in audit.items()
    ]


def aggregate(w, t, items, tag):
    scores = []
    transfer = []
    members = []
    coeff = []
    for g in items:
        diagnostic = g in ORGS
        genes, x = matrices(w, t, g)
        coeff.append(
            dict(
                organ=g,
                calibration="|".join(k for k in organs if k != g),
                **dict(zip(FEATURES, coefficient(g))),
            )
        )
        with np.load(t / f"{g}_300.npz") as z:
            ix = z["ix"]
            q = absolute(z["y"])
        h = {}
        for side in SIDES:
            with np.load(t / "consensus" / f"{g}_{side}.npz") as f:
                h[side] = dict(f)
            for k, v in h[side].items():
                save_rows(
                    members, g, side, k, genes if side == "full" else genes[ix], v
                )
        if diagnostic:
            original = masks(old(), g, 300, genes)
            h["full"].update({k: original[k] for k in WCOLS})
        else:
            fs = pd.read_csv(t / "extra_R" / f"full_{g}.csv")
            h["full"].update({k: categories(fs[k].values) for k in WCOLS})
            for k in WCOLS:
                save_rows(members, g, "full", k, genes, h["full"][k])
        for k, m in h["full"].items():
            transfer.append(
                dict(
                    organ=g,
                    method=k,
                    transfer=objective(q, m[ix]),
                    covered=m.any(1).sum(),
                    dual=(m.sum(1) > 1).sum(),
                    modules=m.shape[1],
                )
            )
        for part in ["AB", "BA"]:
            for k in METHODS:
                a = h[part + "_geo"][k]
                b = h[part + "_tcga"][k]
                scores.append(dict(organ=g, split=part, method=k, **agreement(a, b)))
        for k in WCOLS:
            folder = t / ("wgcna" if diagnostic else "extra_R")
            a, b = [
                categories(pd.read_csv(folder / f"{label}_{g}.csv")[k].values)
                for label in ["geo", "tcga"]
            ]
            if not diagnostic:
                for lab, v in [("geo", a), ("tcga", b)]:
                    save_rows(members, g, lab, k, genes[ix], v)
            scores.append(dict(organ=g, split="no_refs", method=k, **agreement(a, b)))
    csvzip(members, OUT / (tag + "_memberships.csv.gz"))
    pd.DataFrame(coeff).to_csv(OUT / (tag + "_weights.csv"), index=False)
    d = pd.DataFrame(scores)
    d.to_csv(OUT / (tag + "_splits.csv"), index=False)
    tdf = pd.DataFrame(transfer).set_index(["organ", "method"])
    r = d.groupby(["organ", "method"])[["mcc", "dual_mcc", "jaccard"]].agg(
        lambda v: v.values.mean()
    )
    result = tdf.join(r)
    result.to_csv(OUT / (tag + "_scores.csv"))
    summary = []
    for metric in ["mcc", "dual_mcc", "jaccard", "transfer"]:
        p = result[metric].unstack().loc[items]
        p["best3"] = p[WCOLS].max(1, skipna=False)
        if diagnostic and metric == "mcc":
            oldscore = pd.read_csv(OUT / "refit_mcc.csv").set_index("organ")
            for k in ["Learn", "Hard", "Mean"]:
                np.testing.assert_allclose(p[k], oldscore.loc[items, k], atol=1e-10)
        if metric in ["mcc", "transfer"]:
            print(tag, metric, p.round(4).to_string())
        for k in p:
            if p[k].isna().all():
                continue
            v = (p.Bag - p[k]).values
            summary.append(
                dict(
                    metric=metric,
                    control=k,
                    bag=p.Bag.values.mean(),
                    baseline=p[k].values.mean(),
                    delta=v.mean(),
                    wins=(v > 1e-12).sum(),
                    total=len(v),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / (tag + "_summary.csv"), index=False)


def main(w, t, tag):
    items = {"diagnostic": ORGS, "followup": list(NEW)}[tag]
    (t / "consensus").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "4"))) as pool:
        calls = [(w, t, g, side) for g in items for side in SIDES]
        rows = sum(pool.map(fit, calls), [])
    pd.DataFrame(rows).to_csv(OUT / (tag + "_trace.csv"), index=False)
    aggregate(w, t, items, tag)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
