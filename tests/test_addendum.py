import unittest
from itertools import product
from extra import binary_ap
import numpy as np


class BinaryRetrieval(unittest.TestCase):
    def test_all_small_tables(self):
        for n in range(1, 6):
            for y in product([0, 1], repeat=n):
                y = np.array(y)
                if not y.any():
                    self.assertTrue(np.isnan(binary_ap(0, 0, 0, n)))
                    continue
                for p in product([0, 1], repeat=n):
                    p = np.array(p)
                    recall = expected = 0
                    for threshold in sorted(set(p), reverse=True):
                        active = p >= threshold
                        nxt = y[active].sum() / y.sum()
                        expected += (nxt - recall) * y[active].mean()
                        recall = nxt
                    self.assertAlmostEqual(
                        binary_ap(y @ p, p.sum(), y.sum(), n), expected
                    )

    def test_inconsistent_counts(self):
        with self.assertRaises(ValueError):
            binary_ap(1, 9, 9, 10)
