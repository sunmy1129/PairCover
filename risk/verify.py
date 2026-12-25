"""Audit saved folds, calibrated scores, decision costs and project summaries offline."""

import json
import numpy as np
import pandas as pd
from itertools import combinations
from fit import OUT, read, fit, apply
from report import summary, inputs, uniform, KEYS
from paircover.risk import load


def frame(a, b):
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True),
        b.reset_index(drop=True),
        check_dtype=False,
        atol=1e-9,
        rtol=1e-9,
    )


def audit():
    panels, swaps = read()
    data, ledger = inputs(OUT)
    folds = pd.read_csv(OUT / "folds.csv")
    projects = set(panels.project)
    model = load()
    assert len(folds) == 38
    assert model == json.loads((OUT / "risk.json").read_text())
    assert set(model["projects"]) == set(panels.loc[panels.group == "older", "project"])
    for row in folds.itertuples():
        trained = set(row.training.split())
        assert row.test not in trained
        assert trained == (
            projects - {row.test} if row.mode == "lopo" else set(model["projects"])
        )
    d = data[data["mode"] == "later"]
    assert len(d) == 1000 and len(data[data["mode"] == "lopo"]) == 560
    assert set(d.project) == projects - set(model["projects"])
    test = panels.project.isin(d.project)
    valid = swaps.project.isin(d.project)
    refit = fit(panels[~test], swaps[~valid])
    for key in ["panel", "ranking", "exchange"]:
        for col in ["coef", "intercept", "center", "scale"]:
            np.testing.assert_allclose(
                refit[key][col], model[key][col], atol=1e-5, rtol=1e-5
            )
    for code in ["later", "external"]:
        sel = data[data["mode"] == code].dropna(axis=1, how="all")
        assert len(sel), f"Missing {code} evaluation"
        if code == "later":
            p, e = panels[test], swaps[valid]
        else:
            p = pd.read_csv(OUT / "external_panels.csv")
            e = pd.read_csv(OUT / "external_exchanges.csv.gz")
            assert len(sel) == 60 and len(set(sel.project)) == 3
            assert not set(p.series).intersection(panels.series)
            checks = pd.read_csv(OUT / "external_cohorts.csv")
            assert (
                len(checks) == 3
                and checks.source_n.sum() == 130
                and checks.target_n.sum() == 216
            )
            assert set(checks.project) == set(p.project)
            # Includes the exact range check after excluding 143 HCC constants.
            assert checks.set_index("project").common_genes.to_dict() == {
                "GEO_LUAD": 15202,
                "GEO_HCC": 14790,
                "GEO_SCLC": 16810,
            }
            assert (
                (checks[["prior_gsm_matches", "prior_source_profile_matches"]] == 0)
                .all()
                .all()
            )
        a, b = apply(p, e, model)
        frame(a, sel[a.columns])
        frame(b, ledger.loc[ledger["mode"] == code, b.columns])
    assert np.isfinite(ledger[["loss", "tie", "gain"]]).all().all()
    np.testing.assert_allclose(ledger[["loss", "tie", "gain"]].sum(axis=1), 1.0)
    assert (ledger[["loss", "tie", "gain"]] >= 0).all().all()
    assert (data.swaps <= 10).all() and (data.pred_loss <= 1 + 1e-10).all()
    assert (abs(data.ridge - data.risk) <= data.swaps).all()
    assert (data.risk == data.ridge + data.gained - data.lost).all()
    chosen = ledger[ledger.chosen == 1]
    by = chosen.assign(harm=chosen.change.eq(-1), good=chosen.change.eq(1)).groupby(
        KEYS
    )
    ref = data.set_index(KEYS)
    cents = np.ceil(100 * chosen.loss)
    assert (cents.groupby([chosen[k] for k in KEYS]).sum() <= 100).all()
    for k, counts in [
        ("swaps", by.size()),
        ("pred_loss", by.loss.sum()),
        ("pred_gain", by.gain.sum()),
        ("lost", by.harm.sum()),
        ("gained", by.good.sum()),
    ]:
        np.testing.assert_allclose(
            ref[k], counts.reindex(ref.index, fill_value=0), atol=1e-9
        )
    for name, a in summary(data, ledger).items():
        frame(a, pd.read_csv(OUT / (name + ".csv")))
    x = [1, 0, 1, -1, 0, -1, -1, -1]
    for k in range(len(x) + 1):
        q = np.array([max(0, -sum(u)) for u in combinations(x, k)])
        np.testing.assert_allclose(uniform(len(x), k, 2, 4), [q.mean(), (q > 0).mean()])
    print(
        "Verified",
        len(data),
        "evaluation records and",
        len(ledger),
        "exchanges including overlapping sensitivity checks.",
    )


if __name__ == "__main__":
    audit()
