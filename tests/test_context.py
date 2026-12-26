import unittest
import numpy as np
from paircover import context as ct, context_rank as cr


class TestContext(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(45)
        self.x = self.rng.normal(size=(300, 20))
        self.aux = self.rng.normal(size=(300, 15))
        self.ids = np.array([0, 5, 120, 6791, 44849])

    def test_delete_edge(self):
        s = np.corrcoef(self.x)
        a = np.corrcoef(self.aux)
        ok = np.ones(300, bool)
        ok[9:14] = False
        a[~ok] = 0
        a[:, ~ok] = 0
        np.fill_diagonal(s, 0)
        np.fill_diagonal(a, 0)
        i, j = ct.I[self.ids], ct.J[self.ids]
        p, q = ct.endpoint_cosines(s, a, ok, i, j)
        for u, v, r, t in zip(i, j, p, q):
            keep = ok.copy()
            keep[[u, v]] = False
            for k, z in [(u, r), (v, t)]:
                f, g = s[k, keep], a[k, keep]
                self.assertAlmostEqual(
                    z, (f @ g) / (np.linalg.norm(f) * np.linalg.norm(g))
                )
            sc, ac = s.copy(), a.copy()
            sc[u, v] = sc[v, u] = 0.92
            ac[u, v] = ac[v, u] = -0.94
            y = ct.endpoint_cosines(sc, ac, ok, np.array([u]), np.array([v]))
            np.testing.assert_allclose(np.ravel(y), [r, t], atol=1e-12)

    def test_missing(self):
        b = np.full_like(self.aux, np.nan)
        f = ct.archive_features(self.x, [b, self.aux], self.ids)
        np.testing.assert_allclose(f[:, 0], 0.5)
        np.testing.assert_allclose(
            f[:, 1],
            np.abs(np.corrcoef(self.aux)[ct.I[self.ids], ct.J[self.ids]]),
            atol=1e-7,
        )
        np.testing.assert_allclose(f[:, 1], f[:, 13])
        np.testing.assert_allclose(ct.archive_features(self.x, [b], self.ids), 0)
        b[0, 0] = 1
        with self.assertRaises(ValueError):
            ct.archive_features(self.x, [b], self.ids)

    def test_order_and_affine(self):
        f = ct.archive_features(self.x, [self.aux, self.x], self.ids)
        g = ct.archive_features(3 * self.x + 1, [self.x, 4 * self.aux - 1], self.ids)
        np.testing.assert_allclose(f, g, atol=1e-6)

    def test_quota(self):
        a = self.rng.uniform(size=(4, 231))
        for k in (0, 5, 20, 100, None):
            z = cr.decide(*a, k)
            self.assertEqual(len(np.unique(z["idx"])), 100)
            self.assertEqual(len(z["admitted"]), z["k"])
            self.assertEqual(len(z["retained"]), 100 - z["k"])
            if k is not None:
                self.assertEqual(z["k"], k)
        for k in [-1, True, 4.5, 101]:
            with self.assertRaises(ValueError):
                cr.decide(*a, k)
        a[0, 0] = np.nan
        with self.assertRaises(ValueError):
            cr.decide(*a)

    def test_ties(self):
        z = cr.decide(*np.zeros((4, 204)), 7)
        np.testing.assert_array_equal(z["idx"], np.r_[0:93, 100:107])

    def test_roles(self):
        r, c, p, q = self.rng.uniform(size=(4, 251))
        z = cr.decide(r, c, p, q, 14)
        np.testing.assert_array_equal(
            z["retained"], cr.decide(r, c, p, 1 - q, 14)["retained"]
        )
        np.testing.assert_array_equal(
            z["admitted"], cr.decide(r, c, 1 - p, q, 14)["admitted"]
        )

    def test_raw(self):
        bank = [self.rng.normal(size=(300, 36)) for _ in range(10)]
        z = cr.shortlist(self.x, bank, [self.aux, self.x], k=7)
        self.assertEqual(len(set(z["chosen"]) - set(z["baseline"])), 7)
        with self.assertRaises(ValueError):
            cr.shortlist(self.x, bank, [], mask=np.zeros(200))

    def test_schema(self):
        self.assertEqual(len(set(cr.NAMES)), 66)
        self.assertEqual(cr.load()["full"]["columns"], cr.NAMES)
        self.assertEqual(cr.load()["average"]["columns"], cr.NAMES[:45] + ["mean_abs"])
        f = np.zeros((230, 66))
        f[8, 45] = np.nan
        with self.assertRaises(ValueError):
            cr.predict(f, "average")
