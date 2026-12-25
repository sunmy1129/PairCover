import itertools
import unittest
import numpy as np
from paircover.risk import proposals, select, load, predict, shortlist, EXCHANGE, I, J


class Risk(unittest.TestCase):
    def test_constant_expression_is_rejected(self):
        import tempfile
        from pathlib import Path
        from paircover.cli import read
        import pandas as pd

        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "panel.csv"
            x = np.arange(8 * 50, dtype=float).reshape(8, 50)
            x[3] = 0.1
            pd.DataFrame(x).to_csv(f, index_label="gene")
            with self.assertRaisesRegex(ValueError, "constant genes"):
                read(f)
            x[3, 0] = 0.12
            pd.DataFrame(x).to_csv(f, index_label="gene")
            self.assertEqual(read(f).shape, (8, 50))

    def test_exhaustive(self):
        rng = np.random.default_rng(76)
        for cap, budget in [(0, 100), (3, 60), (4, 100), (10, 33), (2, 0)]:
            for _ in range(6):
                p = rng.dirichlet([1, 3, 2], size=8)
                pick = select(p, cap, budget)
                ch = np.ceil(100 * p[:, 0]).astype(int)
                value = p[:, 2] - p[:, 0]
                actual = value[pick].sum()
                brute = max(
                    sum(value[list(c)])
                    for n in range(min(cap, len(p)) + 1)
                    for c in itertools.combinations(range(len(p)), n)
                    if ch[list(c)].sum() <= budget
                )
                self.assertAlmostEqual(actual, brute)
                self.assertLessEqual(ch[pick].sum(), budget)
                self.assertEqual(len(np.unique(pick)), len(pick))

    def test_zero_costs_and_ties(self):
        p = np.array(
            [[0.0, 0.0, 1.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.2, 0.8]]
        )
        self.assertEqual(select(p, 2, 0).tolist(), [0, 3])
        self.assertEqual(select(p, 1, 0).tolist(), [0])
        self.assertEqual(select(np.empty((0, 3))).size, 0)
        self.assertEqual(
            select(np.tile([0.25, 0.125, 0.625], (20, 1))).tolist(), [0, 1, 2, 3]
        )

    def test_invalid(self):
        for x in [[[1.0, 1.0, 1.0]], [[0, 0, np.nan]], [[0, 2, -1]], [[1]], []]:
            with self.assertRaises(ValueError):
                select(x)
        for args in [(-1, 2), (1, -1), (2, 101), (101, 50)]:
            with self.assertRaises(ValueError):
                select([[0.0, 1.0, 0.0]], *args)

    def test_exchange_identity_and_deficit(self):
        rng = np.random.default_rng(618)
        for v in [np.ones(600), rng.normal(size=600)]:
            r, a, new, old = proposals(v, rng.normal(size=600))
            self.assertEqual(set(a), set(r).difference(old).union(new))
            self.assertFalse(set(old) & set(new))
            y = rng.integers(0, 2, len(v))
            self.assertEqual(y[a].sum() - y[r].sum(), (y[new] - y[old]).sum())
            chosen = select(rng.dirichlet([1, 3, 2], size=len(new)))
            worst = np.isin(np.arange(len(v)), r)
            kept = set(r).difference(old[chosen]).union(new[chosen])
            self.assertEqual(100 - worst[list(kept)].sum(), len(chosen))

    def test_no_overlap_between_training_and_later(self):
        fit = load()
        self.assertEqual(len(set(fit["projects"])), 18)
        self.assertFalse(
            set(fit["projects"])
            & set("CHOL KIRP LGG MESO PCPG READ SARC TGCT THYM UVM".split())
        )
        p = predict(fit["exchange"], np.zeros((5, len(EXCHANGE))))
        np.testing.assert_allclose(p.sum(1), 1.0)
        with self.assertRaises(ValueError):
            predict(fit["exchange"], np.zeros((3, 4)))

    def test_public_prediction(self):
        rng = np.random.default_rng(90)
        source = rng.normal(size=(300, 20))
        bank = [rng.normal(size=(300, 21)) for _ in range(10)]
        keep = (I < 270) & (J < 270)
        r = shortlist(source, bank, keep)
        self.assertTrue(keep[r["chosen"]].all())
        self.assertEqual(len(set(r["chosen"])), 100)
        self.assertEqual(len(set(r["chosen"]) - set(r["baseline"])), len(r["selected"]))
        self.assertLessEqual(len(r["selected"]), 10)
        self.assertLessEqual(r["probabilities"][r["selected"], 0].sum(), 1.0 + 1e-12)
