import unittest
import numpy as np
from paircover.recruit import decide
from paircover import multirank as m


class RecruitmentTest(unittest.TestCase):
    def test_identical_retention(self):
        rng = np.random.default_rng(123)
        r, c, p = rng.random((3, 254))
        for k in [None, 0, 4, 17, 99, 100]:
            q = decide(r, c, p, k)
            old = set(sorted(range(len(r)), key=lambda i: -r[i])[:100])
            fixed = set(np.argsort(-c)[:100])
            n = len(fixed - old) if k is None else k
            keep = set(sorted(old, key=lambda i: -c[i])[: 100 - n])
            v = m.order(p, c)
            new = set(sorted(set(range(len(r))) - old, key=lambda i: -v[i])[:n])
            a, b, y = map(set, (q["idx"], q["anchor"], q["both"]))
            self.assertEqual(keep | new, a)
            self.assertEqual(a & old, b & old)
            self.assertEqual(a - old, y - old)
            if k is None:
                self.assertEqual(fixed, b)
            self.assertEqual(len(a), 100)
            self.assertEqual(len(a - old), n)

    def test_ties_and_invalid(self):
        a = np.zeros(200)
        self.assertEqual(set(decide(a, a, a, 1)["idx"]), set(range(99)) | {100})
        for k in [-1, 101, True, 1.2]:
            with self.assertRaises(ValueError):
                decide(a, a, a, k)
        for x in [a - 1, a + 2, a + np.nan, a[:-1]]:
            with self.assertRaises(ValueError):
                decide(a, a, x)
