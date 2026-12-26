"""Verify list identities independently from the decision code. Ratios are descriptive."""

from pathlib import Path
import numpy as np
import pandas as pd
import os, sys

OUT = Path(os.getenv("INCREMENT_OUT", Path(__file__).resolve().parent / "results"))


def audit():
    groups = []
    for prefix, x, y in [
        ("external", "admission", "simple"),
        ("follow", "recruit", "fixed"),
    ]:
        index = ["block", "project", "direction", "draw"]
        lists = pd.read_csv(OUT / f"{prefix}_lists.csv.gz").pivot(
            index=index, columns="model", values="edges"
        )
        panels = (
            pd.read_csv(OUT / f"{prefix}_panels.csv.gz")
            .query("budget=='natural'")
            .set_index(index + ["model"])
        )
        with np.load(OUT / f"{prefix}.npz", allow_pickle=False) as f:
            start = 0
            keys = list(zip(*(f[k] for k in index)))
            edge, rank = f["edge"], f["rank"]
            for key, n, length in zip(keys, f["eligible"], f["lengths"]):
                stop = start + length
                truth = set(edge[start:stop][rank[start:stop] <= n // 20])
                candidates = set(edge[start:stop])
                start = stop
                sets = {k: set(map(int, v.split())) for k, v in lists.loc[key].items()}
                r = sets["ridge"]
                for name, items in sets.items():
                    assert len(items) == 100 and items <= candidates
                    if name != "ridge":
                        record = panels.loc[(*key, name)]
                        assert (
                            len(items & truth),
                            len(items - r),
                            len(items & r & truth),
                            len((items - r) & truth),
                        ) == (
                            record.hits,
                            record.quota,
                            record.retained,
                            record.new_hits,
                        )
                a, b = sets[x], sets[y]
                assert a & r == b & r
                if prefix == "follow":
                    assert a - r == sets["both"] - r and b - r == sets["retention"] - r
                    assert (
                        a & r
                        == sets["ridge_in"] & r
                        == sets["simple_in"] & r
                        == sets["extended_in"] & r
                    )
                groups.append(
                    dict(
                        experiment=prefix,
                        **dict(zip(index, key)),
                        quota=len(a - r),
                        changed=len(a - b),
                        added=len((a - b) & truth),
                        lost=len((b - a) & truth),
                        hits=len((a - r) & truth),
                        base=len((b - r) & truth),
                    )
                )
            assert start == len(rank) == len(edge) and len(keys) == len(lists) == 480
    d = pd.DataFrame(groups)
    agg = (
        d.drop(columns="draw")
        .groupby(["experiment", "block", "project", "direction"])
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    m = agg.groupby(level=0).mean()
    m["gain"] = m.hits - m.base
    np.testing.assert_allclose(m.gain, m.added - m.lost)
    m["hit_per_slot"] = m.hits / m.quota
    m["base_per_slot"] = m.base / m.quota
    m["gain_per_change"] = m.gain / m.changed
    print(m.round(6).to_string())
    for name, v in [("slot_panels", d), ("slot_means", m.reset_index())]:
        p = OUT / (name + ".csv")
        if "--verify" in sys.argv:
            pd.testing.assert_frame_equal(v, pd.read_csv(p), rtol=1e-10, atol=1e-10)
        else:
            v.to_csv(p, index=False, float_format="%.14g")


if __name__ == "__main__":
    audit()
