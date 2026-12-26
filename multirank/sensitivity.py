"""Descriptive sensitivity analyses. These subsets are not confirmatory tests."""

from pathlib import Path
import pandas as pd
import numpy as np
from extract_edges import OUT


def audit():
    s = pd.read_csv(OUT / "studies.csv").set_index("project")
    g = pd.read_csv(OUT / "effects.csv").set_index("project").loc[s.index]
    h = pd.read_csv(OUT / "performance.csv").pivot(
        index="project", columns="model", values="shortfall"
    )
    g["shortfall_reduction"] = h.constant - h.multirank
    groups = {
        "all": s.source_n > 0,
        "different_platforms": s.source_platform != s.target_platform,
        "same_platform": s.source_platform == s.target_platform,
        "without_thyroid": s.source_n > 20,
        "arrays_only": s.target_platform != "RNA",
        "both_n_at_least_30": s[["source_n", "target_n"]].min(axis=1) >= 30,
    }
    rows = []
    for tag, flag in groups.items():
        r = g[flag]
        rows.append(dict(subset=tag, n=len(r), **r.mean().to_dict()))
    pd.DataFrame(rows).to_csv(
        OUT / "sensitivity.csv", index=False, float_format="%.12g"
    )
    e = pd.read_csv(OUT / "proposals.csv.gz")
    e["weight"] = 1 / e.groupby("project").harm.transform("size") / e.project.nunique()
    bins = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.4, 0.5, 1.00001]
    rows = []
    for key in ["pooled", "simplified", "joint", "marginal", "multirank"]:
        for a, b in zip(bins, bins[1:]):
            v = e[(e[key] >= a) & (e[key] < b)]
            if len(v):
                rows.append(
                    dict(
                        model=key,
                        lower=a,
                        upper=min(1.0, b),
                        proposals=len(v),
                        projects=v.project.nunique(),
                        mass=v.weight.sum(),
                        predicted=np.average(v[key], weights=v.weight),
                        observed=np.average(v.harm, weights=v.weight),
                    )
                )
    pd.DataFrame(rows).to_csv(
        OUT / "calibration_bins.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    audit()
