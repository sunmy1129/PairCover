import unittest

from core import ORGS, agreement, corr, freeze, masks, match, np, old, shared
from rivals import nmf, primary, rewire, top_two


class Metrics(unittest.TestCase):
    def setUp(self):
        self.h = np.array(
            [
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 0],
            ],
            bool,
        )
        r = np.random.default_rng(487).uniform(size=(7, 7))
        self.a = r + r.T
        np.fill_diagonal(self.a, 0)

    def test_dual(self):
        x = self.h
        scores = agreement(x, x[:, [1, 2, 0]])
        for key in ["mcc", "dual_mcc", "jaccard"]:
            self.assertAlmostEqual(scores[key], 1)
        self.assertTrue(np.isnan(agreement(x, x[:, :1])["dual_mcc"]))
        self.assertTrue(np.isnan(match(x, np.zeros((7, 2), bool))))

    def test_mcc(self):
        a = self.h
        b = a[[2, 4, 3, 5, 0, 1, 6]]
        i = np.triu_indices(len(a), 1)
        x, y = [shared(m)[i] for m in [a, b]]
        tp = float(sum(x & y))
        fp = float(sum(x & ~y))
        fn = float(sum(~x & y))
        tn = float(sum(~x & ~y))
        expected = (tp * tn - fp * fn) / np.sqrt(
            (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        )
        self.assertAlmostEqual(agreement(a, b)["mcc"], expected)
        self.assertAlmostEqual(corr(x, y), np.corrcoef(x, y)[1, 0])

    def test_match(self):
        a = self.h
        b = a[[2, 4, 3, 5, 0, 1, 6]]

        def avg(a, b):
            return np.mean(
                [max((u & v).sum() / (u | v).sum() for v in b.T) for u in a.T]
            )

        self.assertAlmostEqual(match(a, b), 0.5 * (avg(a, b) + avg(b, a)))

    def test_primary(self):
        keep = primary(self.a, self.h)
        for i in range(len(keep)):
            js = np.where(self.h[i])[0]
            if not len(js):
                self.assertFalse(keep[i].any())
                continue
            avg = [
                self.a[i][self.h[:, j] & (np.arange(len(keep)) != i)].mean() for j in js
            ]
            self.assertTrue(keep[i, js[np.argmax(avg)]])

    def test_swaps(self):
        h = np.tile(self.h, (9, 1))
        p = np.zeros_like(h)
        for i in np.where(h.any(1))[0]:
            p[i, np.where(h[i])[0][i % h[i].sum()]] = True
        snapshots = []
        for r, a, c in rewire(h, p, 31, 10):
            self.assertTrue((p <= r).all())
            self.assertTrue(a > 0 and c > 0)
            for axis in (0, 1):
                np.testing.assert_equal(r.sum(axis), h.sum(axis))
            snapshots.append(r.tobytes())
        self.assertGreater(len(set(snapshots)), 1)
        self.assertEqual(snapshots, [r.tobytes() for r, _, _ in rewire(h, p, 31, 10)])

    def test_graph_factors(self):
        q = nmf(self.a, 3)
        self.assertTrue((q >= 0).all())
        self.assertLess(np.linalg.norm(q @ q.T - self.a), np.linalg.norm(self.a))
        v = top_two(
            np.array([[0.75, 0.1, 0.9], [0.1, 0.2, 0.49], [0.7, 0.6, 0.8]]), 0.5
        )
        np.testing.assert_equal(v.sum(1), [2, 0, 2])

    def test_unchanged(self):
        freeze()
        d = old()
        for n in (300, 1000):
            for g in ORGS:
                records = d[(d.organ == g) & (d["size"] == n) & (d.method == "Learn")]
                h = masks(d, g, n, records.gene.to_numpy())
                self.assertLessEqual(h["Hard"].sum(1).max(), 1)
                self.assertEqual(h["Learn"].sum(1).max(), 2)


if __name__ == "__main__":
    unittest.main()
