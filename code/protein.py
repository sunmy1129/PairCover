"""One frozen candidate universe per panel. A missing annotation is not a true negative."""

import sys
import numpy as np
import pandas as pd
from itertools import combinations
from collections import defaultdict
from pathlib import Path
from paircover import shared
from paircover.ranking import adjusted, mutual
from paircover.predict import stack
from train import load, path
from data import out, spec


def pairs(clusters):
    return {(a, b) for g in clusters for a, b in combinations(sorted(set(g)), 2)}


def networks(raw):
    def tsv(name):
        return pd.read_csv(raw / name, sep="\t", dtype=str, keep_default_na=False)

    info = tsv("hgnc")
    mp = defaultdict(set)
    for r in info[info.status == "Approved"].itertuples():
        for k in r.uniprot_ids.split("|"):
            if k:
                mp[k].add(r.symbol.upper())
    ids = {k: next(iter(v)) for k, v in mp.items() if len(v) == 1}
    cp = tsv("cp")
    portal = []
    for txt in cp.loc[
        cp["Evidence Code"].str.startswith("ECO:0000353("), "Expanded participant list"
    ]:
        keys = [i.split("(")[0].split("-")[0] for i in txt.split("|")]
        portal.append([ids[i] for i in keys if i in ids])
    corum = pairs(
        {
            u.strip().upper()
            for u in txt.split(";")
            if u.strip() not in ("", "-", "None", "N/A")
        }
        for txt in tsv("corum.tsv").subunits_gene_name
    )
    past = corum | pairs(portal)
    for name in ("293T", "HCT116"):
        d = tsv(f"BioPlex_3.0_{name}_DirectedEdges.tsv")
        past.update(
            pairs(
                zip(
                    d["Bait Symbol"].str.strip().str.upper(),
                    d["Prey Symbol"].str.strip().str.upper(),
                )
            )
        )
    table = pd.read_csv(raw / "human.csv", keep_default_na=False)
    selected = table[table.ComplexConfidence <= 3]
    genes = [
        {u.upper() for u in cell.split() if u not in ("-", "None", "nan")}
        for cell in selected.genenames
    ]
    pos = pairs(genes)
    annot = set().union(*genes)
    audit = dict(
        huMAP_rows=len(table),
        classes123=len(selected),
        symbols=len(annot),
        pairs=len(pos),
        prior_edges=len(past),
        overlap=len(past & pos),
        remaining=len(pos - past),
        corum=len(corum),
        cp=len(pairs(portal)),
    )
    return pos, past, annot, audit


def rank_one(w, g, network):
    pos, past, annot, _ = network
    root = path(w, g, 1000)
    models = load(w, g, 1000)
    with np.load(root.with_suffix(".npz")) as f:
        genes = f["genes"].tolist()
        q = stack(f["x0"], [f[f"x{i}"] for i in range(1, 11)])
    s = q.mean(0)
    a = adjusted(s)
    scores = dict(Signed=s, Local=a, Mutual=mutual(s), Source=q[0])
    for k in [
        "Learn",
        "Mean",
        "signed",
        "unsigned",
        "bicor",
        "equal_signed",
        "pooled_signed",
    ]:
        scores[k] = shared(models[k]).astype(float) * 4 + s
    scores["LocalModule"] = shared(models["Learn"]).astype(float) * 6 + a
    ids = [i for i, gene in enumerate(genes) if gene in annot]
    uv = list(combinations(ids, 2))
    names = [(genes[i], genes[j]) for i, j in uv]
    keep = np.array([key not in past for key in names])
    hit = np.array([key in pos for key in names])
    rows = []
    samples = []
    for label, mask in [("excluded", keep), ("all", np.ones_like(keep))]:
        u, v = np.asarray(uv)[mask].T
        y = hit[mask]
        for k, edges in scores.items():
            order = np.argsort(-edges[u, v], kind="stable")
            for rate in [0.005, 0.01, 0.05] if label == "excluded" else [0.01]:
                n = int(np.ceil(rate * len(u)))
                ix = order[:n]
                tp = int(y[ix].sum())
                rows.append(
                    dict(
                        organ=g,
                        method=k,
                        subset=label,
                        rate=rate,
                        eligible=len(ids),
                        N=len(u),
                        known=int(y.sum()),
                        budget=n,
                        hits=tp,
                        precision=tp / n if y.any() else np.nan,
                        recall=tp / y.sum() if y.any() else np.nan,
                    )
                )
                if (
                    label == "excluded"
                    and rate == 0.01
                    and k in ("Local", "Signed", "Mutual")
                ):
                    samples.extend(
                        (g, k, j + 1, genes[u[o]], genes[v[o]], int(y[o]))
                        for j, o in enumerate(ix)
                    )
    return rows, samples


def main(w):
    import json

    nets = networks(w / "inputs")
    (out / "network.json").write_text(json.dumps(nets[-1], indent=2) + "\n")
    rows = []
    seq = []
    for g, *_ in spec["pairs"]:
        r, s = rank_one(w, g, nets)
        rows.extend(r)
        seq.extend(s)
    d = pd.DataFrame(rows)
    d.to_csv(out / "molecular.csv", index=False)
    pd.DataFrame(seq, columns=["organ", "method", "rank", "a", "b", "known"]).to_csv(
        out / "ranked.csv", index=False
    )
    t = d.pivot(index=["subset", "rate", "organ"], columns="method", values="precision")
    t["best3"] = t[["signed", "unsigned", "bicor"]].max(1, skipna=False)
    t.to_csv(out / "precision.csv")
    print(t.groupby(level=[0, 1]).mean().round(4).to_string())
    print(
        t.loc["excluded", 0.01, :][["Local", "best3", "Signed", "Mutual"]]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
