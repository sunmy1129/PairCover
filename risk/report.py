"""Compute paired project summaries, exact uniform controls, and calibration diagnostics."""

from math import comb
import numpy as np
import pandas as pd
from fit import OUT, RESULTS
from functools import lru_cache

METHODS = "ridge adaptive constant unprotected first_10 first_k uniform ranks_only risk cap_only unlimited".split()
KEYS = ["mode", "project", "draw"]


@lru_cache(None)
def uniform(n, k, g, l):
    """Exact expectations over all equally sized subsets, accounting for offsetting successes."""
    den = comb(n, k)
    amount = prob = 0.0
    for a in range(min(k, g) + 1):
        for b in range(a + 1, min(l, k - a) + 1):
            p = comb(g, a) * comb(l, b) * comb(n - g - l, k - a - b) / den
            amount += p * (b - a)
            prob += p
    return amount, prob


def summary(d, e):
    by = []
    cal = []
    diag = []
    assert not d.duplicated(KEYS).any() and not e.duplicated(KEYS + ["swap"]).any()
    counts = (
        e.assign(g=e.change.eq(1), l=e.change.eq(-1)).groupby(KEYS)[["g", "l"]].sum()
    )
    c = d.join(counts, on=KEYS).fillna({"g": 0, "l": 0})
    uniform_stats = np.array(
        [
            uniform(int(t.changes), int(t.swaps), int(t.g), int(t.l))
            for t in c.itertuples()
        ]
    )
    c["uniform_loss"], c["uniform_decline"] = uniform_stats.T
    for mode, panels in c.groupby("mode"):
        q = e[e["mode"] == mode].copy()
        for section, size in (
            [(mode, 20), ("later100", 100)] if mode == "later" else [(mode, 20)]
        ):
            v = panels[panels.draw < size].copy()
            ee = q[q.draw < size].copy()
            assert (v.groupby("project").size() == size).all()
            for task, grp in v.groupby("project"):
                block = ee[ee.project == task]
                for method in METHODS:
                    margin = grp[method] - grp.ridge
                    unif = method == "uniform"
                    rec = dict(
                        panel=section,
                        project=task,
                        method=method,
                        hits=grp[method].mean(),
                        delta=margin.mean(),
                        shortfall=grp.uniform_loss.mean()
                        if unif
                        else (-margin).clip(lower=0).mean(),
                        decline=grp.uniform_decline.mean()
                        if unif
                        else (margin < 0).mean(),
                        strict=np.nan if unif else grp[method + "_strict"].mean(),
                    )
                    by.append(rec)
                neg = (grp.adaptive < grp.ridge).astype(float)
                bad = (block.change < 0).astype(float)
                diag.append(
                    dict(
                        panel=section,
                        project=task,
                        draws=size,
                        changes=grp.changes.mean(),
                        swaps=grp.swaps.mean(),
                        proposed=len(block),
                        accepted=grp.swaps.sum(),
                        pred_loss=grp.pred_loss.mean(),
                        lost=grp.lost.mean(),
                        pred_gain=grp.pred_gain.mean(),
                        gained=grp.gained.mean(),
                        panel_risk=grp.panel_risk.mean(),
                        actual=neg.mean(),
                        max_deficit=max(0, (grp.ridge - grp.risk).max()),
                        panel_brier=((neg - grp.panel_risk) ** 2).mean(),
                        null_brier=((neg - grp.null_risk) ** 2).mean(),
                        exchange_brier=((bad - block.loss) ** 2).mean(),
                        exchange_null=((bad - block.null_loss) ** 2).mean(),
                    )
                )
            for label, t, p in [
                ("panel", v.adaptive < v.ridge, v.panel_risk),
                ("loss", ee.change < 0, ee.loss),
            ]:
                for lo, hi in zip(
                    [0, 0.05, 0.1, 0.2, 0.4], [0.05, 0.1, 0.2, 0.4, 1.01]
                ):
                    s = (p >= lo) & (p < hi)
                    if s.any():
                        cal.append(
                            dict(
                                panel=section,
                                outcome=label,
                                start=lo,
                                end=min(hi, 1.0),
                                n=int(s.sum()),
                                estimated=p[s].mean(),
                                observed=t[s].mean(),
                            )
                        )
    by = pd.DataFrame(by)
    diag = pd.DataFrame(diag)
    records = []
    for code, f in by.groupby("panel"):
        for subset in ["all", "without_PCPG"] if "PCPG" in set(f.project) else ["all"]:
            q = f if subset == "all" else f[f.project != "PCPG"]
            for name, z in q.groupby("method"):
                rec = dict(
                    panel=code,
                    subset=subset,
                    method=name,
                    n=len(z),
                    hits=z.hits.mean(),
                    delta=z.delta.mean(),
                    shortfall=z.shortfall.mean(),
                    decline=z.decline.mean(),
                    worst=z.delta.min(),
                    strict=z.strict.mean(),
                    higher=(z.delta > 1e-9).sum(),
                    lower=(z.delta < -1e-9).sum(),
                )
                records.append(rec)
    return {
        "study": by,
        "calibration": pd.DataFrame(cal),
        "audit": diag,
        "summary": pd.DataFrame(records),
    }


def inputs(base=RESULTS):
    d = pd.read_csv(base / "decisions.csv")
    e = pd.read_csv(base / "exchange_predictions.csv.gz")
    if (base / "external_decisions.csv").exists():
        d = pd.concat(
            [d, pd.read_csv(base / "external_decisions.csv")], ignore_index=True
        )
        e = pd.concat(
            [e, pd.read_csv(base / "external_predictions.csv.gz")], ignore_index=True
        )
    return d, e


if __name__ == "__main__":
    tables = summary(*inputs(OUT))
    for name, df in tables.items():
        df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    print(
        tables["summary"]
        .query(
            "subset=='all' and method in ('risk','first_k','ridge','adaptive','uniform')"
        )
        .round(4)
        .to_string(index=False)
    )
    print(tables["audit"].groupby("panel").mean(numeric_only=True).round(4).to_string())
