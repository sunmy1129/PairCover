"""Exploratory audit written after the primary experiment. No fitting here."""

from pathlib import Path
import sys, json
from itertools import combinations
import pandas as pd
import numpy as np
from protein import networks
from evaluate import groups
from data import out, spec
from train import load, path
from paircover import shared


def binary_ap(hits, predicted, positives, n):
    if (
        not 0 <= hits <= min(predicted, positives)
        or max(predicted, positives) > n
        or predicted + positives - hits > n
        or n == 0
    ):
        raise ValueError("Invalid counts")
    if positives == 0:
        return np.nan
    rate = positives / n
    if predicted == 0 or predicted == n:
        return rate
    recall = hits / positives
    return recall * (hits / predicted) + (1 - recall) * rate


def huri(raw):
    d = pd.read_csv(raw / "hgnc", sep="\t", dtype=str, keep_default_na=False)
    d = d[
        (d.status == "Approved") & d.ensembl_gene_id.str.fullmatch("ENSG[0-9]+")
    ].copy()
    d = d[~d.ensembl_gene_id.duplicated(False) & ~d.symbol.duplicated(False)]
    m = dict(zip(d.ensembl_gene_id, d.symbol.str.upper()))
    p = pd.read_csv(raw / "HuRI.tsv", sep="\t", header=None, dtype=str)
    edges = {
        tuple(sorted((m[a], m[b])))
        for a, b in p.itertuples(index=False, name=None)
        if a in m and b in m and m[a] != m[b]
    }
    complexes, old, _, _ = networks(raw)
    banned = complexes | old
    meta = dict(
        rows=len(p),
        mapped_distinct=len(edges),
        removed=len(banned & edges),
        remaining=len(edges - banned),
    )
    (out / "huri.json").write_text(json.dumps(meta, indent=2) + "\n")
    return edges, banned


def audit(w):
    pairs, banned = huri(w / "inputs")
    present = set().union(*pairs)
    rows = []
    for organ, *_ in spec["pairs"]:
        k = path(w, organ, 1000)
        masks = load(w, organ, 1000)
        with np.load(k.with_suffix(".npz")) as d:
            genes = d["genes"].tolist()
        assert genes == sorted(genes)
        i, j = np.array(
            list(combinations([i for i, g in enumerate(genes) if g in present], 2))
        ).T
        tags = [(genes[a], genes[b]) for a, b in zip(i, j)]
        unseen = np.array([x not in banned for x in tags])
        known = np.array([x in pairs for x in tags])
        for method, h in masks.items():
            q = shared(h)[i, j]
            for subset, idx in [("excluded", unseen), ("all", np.ones_like(known))]:
                n = int(idx.sum())
                positives = int(known[idx].sum())
                predicted = int(q[idx].sum())
                hits = int((q[idx] & known[idx]).sum())
                ap = binary_ap(hits, predicted, positives, n)
                rows.append(
                    dict(
                        organ=organ,
                        method=method,
                        subset=subset,
                        n=n,
                        known=positives,
                        within=predicted,
                        hits=hits,
                        ap=ap,
                        lift=ap * n / positives if positives else np.nan,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(out / "huri.csv", index=False)
    s = pd.read_csv(out / "scores.csv")
    c = pd.read_csv(out / "contrasts.csv")
    z = c[c.comparison.isin(["best3", "bestAll", "Mean", "Hard"])].groupby(
        ["size", "comparison"]
    )
    z[
        ["delta", "grouping", "coverage_change", "common_delta", "common_genes"]
    ].mean().to_csv(out / "attribution.csv")
    comparisons = []
    for label, sel, col, n in [
        ("huri_excluded", d[d.subset == "excluded"], "lift", 1000),
        ("huri_all", d[d.subset == "all"], "lift", 1000),
    ] + [("edge_f1", s[s["size"] == n], "f1", n) for n in (300, 1000)]:
        a = sel.pivot(index="organ", columns="method", values=col)
        for key in ["best3", "bestAll"]:
            a[key] = a[groups(n)[key]].max(axis=1)
        f = a[["Learn", "Mean", "best3", "bestAll"]].copy()
        f.insert(0, "size", n)
        f.insert(0, "endpoint", label)
        comparisons.append(f.reset_index())
    x = pd.concat(comparisons, ignore_index=True)
    x.to_csv(out / "secondary.csv", index=False)
    print(
        x.groupby(["endpoint", "size"])[["Learn", "Mean", "best3", "bestAll"]]
        .mean()
        .round(5)
        .to_string()
    )
    print(
        d[(d.method == "Learn") & (d.subset == "excluded")]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
