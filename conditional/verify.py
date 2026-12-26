"""Offline cross-check of training, results, constraints and paired inference."""

import hashlib
from itertools import product
from collect import ROOT, HERE, model, OUT, np, pd, risk
from learn import train
from conditional.evaluate import assess, summaries
from development import check
from policy_audit import uniform


def load(name):
    return pd.read_csv(OUT / name)


def verify():
    for line in (HERE / "LOCK.sha256").read_text().splitlines():
        key, path = line.split("  ")
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == key, path
    check()
    fit = train(load("dev_exchanges.csv.gz"))
    for a, b in zip(fit["heads"], model.load()["heads"]):
        np.testing.assert_allclose(a["coef"], b["coef"], atol=1e-6)
    x = load("test_exchanges.csv.gz")
    b = load("test_panels.csv.gz")
    a = load("audit.csv")
    c = load("decisions.csv")
    n = len(load("studies.csv"))
    assert len(b) == 20 * n == len(c) and len(x) == len(a)
    assert set(b.project).isdisjoint(fit["training"])
    assert not x.duplicated(["project", "draw", "position"]).any()
    assert set(b.project) == set(load("studies.csv").project)
    aa, cc, r, h = assess(x, b)
    pd.testing.assert_frame_equal(aa, a, check_dtype=False, atol=1e-9)
    pd.testing.assert_frame_equal(cc, c, check_dtype=False, atol=1e-9)
    for k, v in summaries(aa, cc, r, h).items():
        pd.testing.assert_frame_equal(v, load(k + ".csv"), check_dtype=False, atol=1e-9)
    policy = load("audit_policy.csv").set_index(["project", "draw"])
    actual = []
    for row in c.itertuples():
        u = a[(a.project == row.project) & (a.draw == row.draw)]
        assert len(u) == row.proposals
        y = u.after - u.before
        expected = uniform(y, int(row.joint_n))
        record = policy.loc[(row.project, row.draw)]
        np.testing.assert_allclose(
            expected,
            [
                record.uniform_h100 - row.ridge,
                record.uniform_expected_shortfall,
                record.uniform_decline_probability,
            ],
            atol=1.0e-8,
        )
        assert y.sum() + row.ridge == row.adaptive
        sel = u.use_joint == 1
        assert row.joint == row.ridge + y[sel].sum()
        assert (
            row.ridge_strict + (u.after_strict - u.before_strict)[sel].sum()
            == row.joint_strict
        )
        assert row.pooled == row.ridge + y[u.use_pooled == 1].sum()
        assert sel.sum() <= 10 and sel.sum() >= abs(row.joint - row.ridge)
        val = u.pooled_gain - u.pooled_loss
        assert val[sel].sum() + 1e-9 >= 0.9 * val[u.use_pooled == 1].sum()
        loss = row.fraction * u.joint_loss + (1 - row.fraction) * u.pooled_loss
        assert np.ceil(100 * loss[sel]).sum() == row.budget_charge <= 100
    for project, u in a.groupby("project"):
        harm = (u.before > u.after).astype(float)
        r = (u.pooled_loss - harm) ** 2 - (u.joint_loss - harm) ** 2
        v = c[c.project == project]
        actual.append(
            [r.mean(), (v.joint - v.ridge).mean(), (v.joint - v.pooled).mean() + 0.10]
        )
    tests = load("tests.csv").set_index("endpoint")
    for k, v in zip(["brier", "versus_ridge", "margin"], np.array(actual).T):
        row = tests.loc[k]
        signs = np.array([sum(t) for t in product(*[(s, -s) for s in v])])
        np.testing.assert_allclose(v.mean(), row["mean"], atol=1e-10)
        assert (signs >= v.sum() - 1.0e-10).sum() == row.right_count
        assert (abs(signs) >= abs(v.sum()) - 1.0e-10).sum() == row.extreme
    print(
        f"Confirmed {n} comparisons, {len(c)} panels, {len(a)} proposals, all gain floors and the three exact tests."
    )


if __name__ == "__main__":
    verify()
