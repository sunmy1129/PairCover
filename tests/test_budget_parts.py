import unittest
import numpy as np
from paircover import budget
from paircover.budget_parts import components


class StratumTests(unittest.TestCase):
    def test_composition(self):
        x = np.random.default_rng(55).random((4, 251))
        for k in [None, 0, 5, 20, 100]:
            d = budget.scores(*x, k)
            z = components(d)
            keep = set(d["ridge"])
            fixed = set(d["anchor"])
            learned = set(d["idx"])
            self.assertEqual(set(z["fixed"]), fixed)
            self.assertEqual(set(z["proposed"]), learned)
            self.assertEqual(set(z["retain_only"]), (learned & keep) | (fixed - keep))
            self.assertEqual(set(z["recruit_only"]), (fixed & keep) | (learned - keep))
