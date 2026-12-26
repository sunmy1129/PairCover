import itertools, unittest
import numpy as np
from paircover.matched import constrained_order, matched_shortlist


class TestMatched(unittest.TestCase):
    def test_optimality(self):
        rng = np.random.default_rng(7318)
        r = [0, 1, 2, 3]
        for _ in range(15):
            scores = rng.integers(-3, 4, size=9)
            for k in range(5):
                top = constrained_order(scores, r, k)
                self.assertEqual(len(set(top) - set(r)), k)
                self.assertEqual(len(set(top)), 4)
                self.assertTrue(np.all(np.diff(scores[top]) <= 0))
                self.assertEqual(
                    scores[top].sum(),
                    max(
                        scores[list(v)].sum()
                        for v in itertools.combinations(range(9), 4)
                        if len(set(v) - set(r)) == k
                    ),
                )

    def test_validation(self):
        for k in [-1, 3, 2.3]:
            with self.assertRaises(ValueError):
                constrained_order(np.zeros(4), [0, 1], k)
        with self.assertRaises(ValueError):
            constrained_order(np.zeros(4), [1, 1], 1)
        self.assertEqual(constrained_order(np.ones(4), [1, 3], 1).tolist(), [0, 1])

    def test_matches_reference_count(self):
        rng = np.random.default_rng(933)
        x = matched_shortlist(
            rng.normal(size=(300, 20)), [rng.normal(size=(300, 28)) for _ in range(10)]
        )
        self.assertEqual(
            len(set(x["chosen"]) - set(x["baseline"])),
            len(set(x["fixed"]) - set(x["baseline"])),
        )
        self.assertTrue(np.all((x["loss"] >= 0) & (x["loss"] <= 1)))
