"""Independent integer-count verification and accounting of changed nominations."""

from common9 import *
from paircover import context_rank as cr
from collections import Counter
from fractions import Fraction
from math import lcm


def exact(values):
    den = lcm(*(v.denominator for v in values))
    scores = [int(v * den) for v in values]
    freq = Counter({0: 1})
    for v in scores:
        nxt = Counter()
        for total, k in freq.items():
            nxt[total + v] += k
            nxt[total - v] += k
        freq = nxt
    assert sum(freq.values()) == 2 ** len(scores)
    return sum(v for s, v in freq.items() if s >= sum(scores)), sum(
        v for s, v in freq.items() if abs(s) >= abs(sum(scores))
    )


def audit_tests(draws):
    tests = pd.read_csv(OUT / "tests.csv")
    assert list(zip(tests.ref, tests.metric)) == [
        ("gene", "hits"),
        ("average", "hits"),
        ("mean", "hits"),
        ("gene", "loss"),
    ]
    d = draws.loc[draws.budget == "natural"]
    assert (d.groupby(["site", "direction", "method"]).size() == 20).all()
    for row in tests.itertuples():
        p = d.pivot(
            index=["block", "site", "direction", "draw"],
            columns="method",
            values=row.metric,
        )
        contrasts = (p.split - p[row.ref]) * (1 if row.metric == "hits" else -1)
        v = [Fraction(int(x.sum()), len(x)) for _, x in contrasts.groupby(level=0)]
        right, two = exact(v)
        assert len(v) == row.n and right == row.right and 2 ** len(v) == row.total
        np.testing.assert_allclose(
            [right / row.total, two / row.total, float(sum(v) / len(v))],
            [row.one_sided, row.two_sided, row.mean],
            atol=1e-12,
        )
    for raw, adj in [("one_sided", "holm"), ("two_sided", "holm_two")]:
        sorted_tests = tests.sort_values(raw)
        last = 0
        for ix, r in enumerate(sorted_tests.itertuples()):
            last = min(1, max(last, (len(tests) - ix) * getattr(r, raw)))
            assert abs(last - getattr(r, adj)) < 1e-12
    print(
        "All four block tests matched exact integer convolution and the step-down correction."
    )


def changes():
    rec = []
    with np.load(OUT / "new.npz") as f:
        a = dict(f)
    for ix, (left, right) in enumerate(zip(a["offsets"], a["offsets"][1:])):
        sl = slice(left, right)
        x, c, pool = a["features"][sl], a["fixed"][sl], a["pool"][sl]
        assert len(set(a["genes"][ix])) == 300
        r = x[:, 0]
        old = np.argsort(-r, kind="stable")[:100]
        incumbent = np.isin(np.arange(len(x)), old)
        k = len(set(np.argsort(-c, kind="stable")[:100]) - set(old))

        def z(v):
            return (v - np.mean(v)) / max(np.std(v, ddof=1), 0.01)

        def take(v):
            scores = 0.75 * z(v) + 0.25 * z(c)

            def first(group, count):
                idx = np.flatnonzero(group)
                return idx[np.argsort(-scores[idx], kind="stable")[:count]]

            return np.r_[first(incumbent, 100 - k), first(~incumbent, k)]

        prob = {key: cr.predict(x, key) for key in ["full", "mean", "gene", "average"]}
        rules = {key: take(v) for key, v in prob.items()}
        expected = np.r_[rules["full"][: 100 - k], rules["mean"][100 - k :]]
        assert set(pool[expected]) == set(a["chosen"][ix])
        # Exploratory alternatives with no extra tree fitting.
        for w in [0.25, 0.5, 0.75]:
            rules[f"blend_{int(w*100)}"] = take(
                (1 - w) * z(prob["gene"]) + w * z(x[:, 46])
            )
        y = a["rank"][sl] <= a["eligible"][ix] // 20
        for key, test in rules.items():
            new = np.setdiff1d(expected, test)
            gone = np.setdiff1d(test, expected)
            assert len(new) == len(gone)
            du = int(y[new].sum()) - int(y[gone].sum())
            assert du == int(y[expected].sum()) - int(y[test].sum())
            if key == "mean":
                assert incumbent[new].all() and incumbent[gone].all()
            if key == "full":
                assert not incumbent[new].any() and not incumbent[gone].any()
            rec.append(
                dict(
                    site=a["site"][ix],
                    block=a["block"][ix],
                    ref=key,
                    changed=len(new),
                    inside=int(incumbent[new].sum()),
                    outside=int((~incumbent[new]).sum()),
                    gained=int(y[new].sum()),
                    lost=int(y[gone].sum()),
                    difference=du,
                    split_hits=int(y[expected].sum()),
                    other_hits=int(y[test].sum()),
                )
            )
    df = pd.DataFrame(rec)
    blocks = df.drop(columns="site").groupby(["ref", "block"], as_index=False).mean()
    means = blocks.drop(columns="block").groupby(["ref"], as_index=False).mean()
    ref = (
        pd.read_csv(OUT / "summary.csv").query("budget=='natural'").set_index("method")
    )
    for row in means.itertuples():
        if row.ref in ref.index:
            np.testing.assert_allclose(
                row.other_hits, ref.loc[row.ref, "hits"], atol=1e-10
            )
        np.testing.assert_allclose(row.split_hits, ref.loc["split", "hits"], atol=1e-10)
    for name, s in [("change_blocks", blocks), ("changes", means)]:
        path = OUT / (name + ".csv")
        if "--write" in sys.argv:
            s.to_csv(path, index=False, float_format="%.14g")
        pd.testing.assert_frame_equal(s, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    print(means.round(4).to_string(index=False))


if __name__ == "__main__":
    audit_tests(pd.read_csv(OUT / "draws.csv.gz"))
    changes()
