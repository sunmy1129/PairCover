import unittest
import numpy as np
from paircover import admission as a, endpoint as ep


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(83)
        self.s = self.rng.random((4, 238))

    def test_equal_retention(self):
        for k in [None, 0, 5, 10, 20, 99, 100]:
            z = a.decide(*self.s, k)
            top = set(z["ridge"])
            simple = set(z["simple"])
            new = set(z["idx"])
            self.assertEqual(simple & top, new & top)
            self.assertEqual(len(new - top), z["k"])
            self.assertEqual(len(set(z["anchor"]) - top), z["k"])
            self.assertEqual(len(new), 100)
            self.assertEqual(len(simple), 100)
            if k is None:
                self.assertEqual(set(z["anchor"]), set(np.argsort(-self.s[1])[:100]))
            if k:
                self.assertEqual(
                    new - top,
                    set([j for j in np.argsort(-self.s[3]) if j not in top][:k]),
                )

    def test_null_and_ties(self):
        r, c, p, _ = self.s
        for k in [None, 1, 10, 100]:
            v = a.decide(r, c, p, p, k)
            np.testing.assert_array_equal(v["idx"], v["simple"])
        z = a.decide(*np.ones((4, 200)), k=5)
        self.assertEqual(set(z["idx"]), set(range(95)) | set(range(100, 105)))

    def test_invalid(self):
        for k in [-1, True, 101, 0.7]:
            with self.assertRaises(ValueError):
                a.decide(*self.s, k)
        with self.assertRaises(ValueError):
            a.decide(*self.s[:, :199])
        for value in [-0.1, 1.01, np.nan]:
            self.s[3, 12] = value
            with self.assertRaises(ValueError):
                a.decide(*self.s)

    def test_features(self):
        x = self.rng.normal(size=(300, 20))
        b = [self.rng.normal(size=(300, 25)) for _ in range(10)]
        pool = np.arange(500)
        f = ep.features(x, b, pool)
        self.assertEqual(f.shape, (500, 20))
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_allclose(
            f, ep.features(x * 2 + 3, [q * 3 - 4 for q in b], pool), atol=1e-6
        )
        np.testing.assert_allclose(f, ep.features(x, b[::-1], pool), atol=1e-6)
        expected = np.sort(x.std(1, ddof=1))
        a0 = (np.searchsorted(expected, x.std(1, ddof=1)) + 0.5) / 300
        np.testing.assert_allclose(
            f[:, 2], np.minimum(a0[ep.I[pool]], a0[ep.J[pool]]), atol=1e-6
        )
        changed = x.copy()
        changed[0] += 50.0
        g = ep.features(changed, b, pool)
        self.assertGreater(np.max(abs(f - g)), 0.01)
        np.testing.assert_allclose(np.corrcoef(changed), np.corrcoef(x), atol=1e-10)

    def test_api(self):
        x = self.rng.normal(size=(300, 20))
        b = [self.rng.normal(size=(300, 25)) for _ in range(10)]
        mask = ep.J < 190
        z = a.shortlist(x, b, mask, 10)
        v = a.shortlist(
            np.asfortranarray(x), [np.asfortranarray(q) for q in b], mask, 10
        )
        for key in ["chosen", "comparator", "baseline", "fixed"]:
            np.testing.assert_array_equal(z[key], v[key])
            self.assertTrue(mask[v[key]].all())
        self.assertEqual(len(set(z["chosen"]) - set(z["baseline"])), 10)
        self.assertEqual(
            set(z["chosen"]) & set(z["baseline"]),
            set(z["comparator"]) & set(z["baseline"]),
        )


if __name__ == "__main__":
    unittest.main()
