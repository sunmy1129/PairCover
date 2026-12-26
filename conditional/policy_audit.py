"""Exploratory audit of the fixed decisions. No refitting or model selection."""

from math import comb
from pathlib import Path
import os
import numpy as np
import pandas as pd

OUT = Path(os.getenv("COND_OUT", Path(__file__).resolve().parent / "results"))


def uniform(y, k):
    """Exact expected downside for a random size-k subset without replacement."""
    p, z, m = [int((y == v).sum()) for v in (1, 0, -1)]
    count = comb(p + z + m, k)
    hits = short = below = total = 0
    for plus in range(min(k, p) + 1):
        for minus in range(min(k - plus, m) + 1):
            w = comb(p, plus) * comb(m, minus) * comb(z, k - plus - minus)
            total += w
            hits += w * (plus - minus)
            short += w * max(0, minus - plus)
            below += w * int(minus > plus)
    assert total == count
    return hits / count, short / count, below / count


def audit():
    a = pd.read_csv(OUT / "audit.csv")
    c = pd.read_csv(OUT / "decisions.csv")
    diag = []
    for r in c.itertuples():
        q = a[(a.project == r.project) & (a.draw == r.draw)]
        hits, short, below = uniform(q.after - q.before, r.joint_n)
        assert abs(r.ridge + hits - r.uniform) < 1e-8
        diag.append(
            dict(
                project=r.project,
                draw=r.draw,
                uniform_h100=r.ridge + hits,
                uniform_expected_shortfall=short,
                uniform_decline_probability=below,
                guard_invoked=r.guard_used,
                guard_delta=r.joint - r.unrestricted,
                harm_over_one=int(r.joint_harm > 1),
                gained=r.joint_gain,
                lost=r.joint_harm,
                floor_surplus=r.value - r.value_floor,
            )
        )
    data = pd.DataFrame(diag)
    data.to_csv(OUT / "audit_policy.csv", index=False, float_format="%.12g")
    table = pd.read_csv(OUT / "means.csv")
    table.loc[table.model == "uniform", "shortfall"] = (
        data.uniform_expected_shortfall.mean()
    )
    table.loc[table.model == "uniform", "below"] = (
        data.uniform_decline_probability.mean()
    )
    table.to_csv(OUT / "policy_summary.csv", index=False, float_format="%.12g")
    print(data.groupby("project").mean().round(4).to_string())
    print(data.mean(numeric_only=True).round(6))


if __name__ == "__main__":
    audit()
