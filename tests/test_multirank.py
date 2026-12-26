import unittest
import numpy as np
from paircover import multirank as m, conditional


class TestJointPool(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1048)
        self.fit = m.load()

    def test_export(self):
        self.assertEqual(list(m.SUPPORT), self.fit["support"]["columns"])
        est = {
            "offset": 0.0,
            "trees": [[[0, 0, 0.5, 1, 2, 0], [-1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1]]],
        }
        np.testing.assert_allclose(
            m.evaluate(np.array([[0.5], [0.501]]), est), m.expit([-1.0, 1.0])
        )
        with self.assertRaises(ValueError):
            m.evaluate(np.array([[np.nan]]), est)

    def test_diagnose(self):
        q = np.array([1.0, 0.0, 0.5])
        joint = np.array([[0.6, 0.4, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(m.diagnose(q, [0, 1], [1, 2], joint), [0.9, 0])

    def test_no_exchange(self):
        f = self.rng.normal(size=(240, len(m.NAMES)))
        a = np.array([], int)
        v = m.predict(
            f, a, a, np.empty((0, len(conditional.KEYS))), np.empty((0, 3)), self.fit
        )
        self.assertEqual(len(v["loss"]), 0)
        self.assertEqual(len(v["score"]), 240)
        np.testing.assert_allclose(m.standard(np.zeros(250)), 0)

    def test_order(self):
        x = self.rng.normal(size=(235, len(m.NAMES)))
        a = m.heads(x, self.fit["support"])
        b = m.heads(x[::-1], self.fit["support"])
        np.testing.assert_allclose(a, np.array(b)[:, ::-1])

    def test_public_shortlist(self):
        s = self.rng.normal(size=(300, 20))
        r = [self.rng.normal(size=(300, 40)) for _ in range(10)]
        keep = (m.I < 160) & (m.J < 160)
        x = m.shortlist(s, r, keep)
        alt = m.shortlist(np.asfortranarray(s), [np.asfortranarray(a) for a in r], keep)
        for key in ("chosen", "score", "loss"):
            np.testing.assert_array_equal(alt[key], x[key])
        self.assertEqual(len(set(x["chosen"])), 100)
        self.assertTrue(keep[x["chosen"]].all())
        self.assertTrue(np.all(np.diff(x["score"]) <= 0))
        self.assertTrue(200 <= x["size"] <= 800)
        self.assertEqual(len(x["loss"]), len(x["incumbent"]))
        for v in ("hit", "loss"):
            self.assertTrue(((x[v] >= 0) & (x[v] <= 1)).all())
        with self.assertRaises(ValueError):
            m.shortlist(s, r, np.zeros_like(keep))


if __name__ == "__main__":
    unittest.main()
