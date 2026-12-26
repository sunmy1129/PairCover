import itertools, unittest
import numpy as np
from paircover import budget
from paircover.matched import constrained_order


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9038)
        self.x = self.rng.random((4, 257))

    def test_feasibility(self):
        for k in [None, 0, 1, 12, 99, 100]:
            v = budget.scores(*self.x, k)
            for use in [v["keep"], v["selected"]]:
                self.assertEqual(use.sum(), 100)
                self.assertEqual((use & ~v["old"]).sum(), v["k"])
            self.assertGreaterEqual(v["proxy_bound"], -1e-10)
            if k is None:
                np.testing.assert_array_equal(v["anchor"], np.argsort(-self.x[1])[:100])

    def test_fallback(self):
        # No disagreement recovers a matched linear ranking.
        a, b, c, d = self.x
        w = budget.scores(a, b, c, c)
        np.testing.assert_array_equal(
            w["idx"], constrained_order(w["center"], w["ridge"], w["k"])
        )
        z = budget.scores(*self.x, params=(1.0, 1.0, 1.0))
        np.testing.assert_array_equal(z["idx"], z["anchor"])
        self.assertEqual(z["proxy_bound"], 0.0)

    def test_exact_box(self):
        # Independent enumeration of every vertex and feasible set in a small problem.
        c = self.rng.normal(size=7)
        u = self.rng.random(7)
        vertices = c + u * np.array(list(itertools.product([-1.0, 1.0], repeat=7)))
        r = np.array([0, 1, 2, 3])
        for k in range(4):
            allowed = [
                np.isin(np.arange(7), t)
                for t in itertools.combinations(range(7), 4)
                if len(set(t) - set(r)) == k
            ]
            for anchor in allowed:
                score = c + np.where(anchor, u, -u)
                choice = constrained_order(score, r, k)
                x = np.isin(np.arange(7), choice).astype(int)
                worst = np.min(vertices @ (x - anchor))
                best = max(np.min(vertices @ (v.astype(int) - anchor)) for v in allowed)
                self.assertAlmostEqual(worst, best)
                self.assertGreaterEqual(worst, -1.0e-12)
                self.assertAlmostEqual(worst, (x - anchor) @ score)

    def test_bounds(self):
        v = budget.scores(*self.x)
        for _ in range(40):
            p = v["center"] + self.rng.uniform(-1, 1, len(v["center"])) * v["radius"]
            x = v["selected"].astype(int)
            self.assertGreaterEqual((x - v["keep"]) @ p + 1.0e-12, v["proxy_bound"])
            y = self.rng.integers(2, size=len(p))
            self.assertLessEqual(y[v["ridge"]].sum() - y[v["idx"]].sum(), v["k"])

    def test_ties_and_invalid(self):
        z = np.ones((4, 240))
        v = budget.scores(*z)
        self.assertEqual(v["k"], 0)
        np.testing.assert_array_equal(v["idx"], np.arange(100))
        for bad in [-1, 101, 2.5]:
            with self.assertRaises(ValueError):
                budget.scores(*self.x, k=bad)
        for bad in [-0.1, 1.1, np.nan]:
            z[2, 10] = bad
            with self.assertRaises(ValueError):
                budget.scores(*z)

    def test_no_target_and_layout(self):
        s = self.rng.normal(size=(300, 20))
        bank = [self.rng.normal(size=(300, 29)) for _ in range(10)]
        mask = budget.J < 180
        a = budget.shortlist(s, bank, mask)
        b = budget.shortlist(
            np.asfortranarray(s), [np.asfortranarray(v) for v in bank], mask
        )
        for key in ("chosen", "baseline", "fixed"):
            np.testing.assert_array_equal(a[key], b[key])
            self.assertTrue(mask[a[key]].all())


if __name__ == "__main__":
    unittest.main()
