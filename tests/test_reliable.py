import json
import unittest
import tempfile
from pathlib import Path
from itertools import permutations, combinations
import numpy as np
import pandas as pd
from paircover.reliable import (
    jackknife,
    alignment,
    concordance,
    weight,
    calibrate,
    shortlist,
    rank,
    comparisons,
    predict_features,
    features,
    NAMES,
)
from paircover.predict import stack
from paircover.reliable_cli import run


class RankingTests(unittest.TestCase):
    def test_deletion_identity(self):
        x = np.random.default_rng(11).normal(size=(12, 9))
        direct = np.array(
            [
                np.corrcoef(np.delete(x, k, axis=1))[np.triu_indices(12, 1)]
                for k in range(9)
            ]
        )
        np.testing.assert_allclose(jackknife(x), direct.std(0) * np.sqrt(8), atol=2e-13)
        x[0] = [1] + [0] * 8
        self.assertAlmostEqual(jackknife(x)[0], np.sqrt(8))

    def test_all_gene_permutations(self):
        rng = np.random.default_rng(10)
        for n in [4, 5, 6]:
            x, y = [np.corrcoef(rng.normal(size=(n, 10))) for _ in range(2)]
            ij = np.triu_indices(n, 1)
            a = x[ij] - x[ij].mean()
            null = [a @ y[np.ix_(p, p)][ij] for p in permutations(range(n))]
            self.assertAlmostEqual(
                alignment(x, y), (null[0] - np.mean(null)) / np.std(null), places=10
            )
            self.assertEqual(concordance(x, x), 1.0)
            self.assertEqual(concordance(x, -x), 0.0)
            self.assertEqual(alignment(x, np.zeros_like(x)), 0.0)

    def test_exhaustive_shortlist_optimum_and_hit_bound(self):
        rng = np.random.default_rng(20)
        for n in range(4, 9):
            local = rng.permutation(n)
            transfer = rng.integers(-2, 5, n)
            for k in range(1, n):
                base = set(np.argsort(-local)[:k])
                for b in range(k + 1):
                    sel = shortlist(local, transfer, k, b)
                    allowed = [
                        v for v in combinations(range(n), k) if len(set(v) - base) <= b
                    ]
                    self.assertEqual(len(set(sel)), k)
                    self.assertLessEqual(len(set(sel) - base), b)
                    self.assertEqual(
                        transfer[sel].sum(),
                        max(transfer[list(v)].sum() for v in allowed),
                    )
                    for positives in combinations(range(n), 2):
                        self.assertLessEqual(
                            len(base.intersection(positives))
                            - len(set(sel).intersection(positives)),
                            b,
                        )

    def test_uniform_comparisons(self):
        x = np.arange(400).reshape(200, 2)
        y = np.arange(200)
        a = comparisons(x, y, 18)
        self.assertTrue((a > 0).all())
        np.testing.assert_array_equal(a, comparisons(x, y, 18))

    def test_downside_and_tie_rule(self):
        self.assertEqual(calibrate([[0, 1, 1, 6, 10], [0, 1, 1, -3, -9]]), 0.25)
        self.assertEqual(weight(2.0), 0.0)
        self.assertEqual(weight(5.0), 1.0)

    def test_deployment_and_reference_independence_of_local(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(300, 20))
        rs = [rng.normal(size=(300, 12)) for _ in range(10)]
        p = rank(x, rs)
        q = rank(x, [r[::-1] for r in rs])
        np.testing.assert_allclose(p.scores["local"], q.scores["local"], atol=1e-15)
        mask = np.arange(44850) % 2 == 1
        self.assertEqual(len(p.select(mask)), 100)
        self.assertTrue(mask[p.select(mask)].all())
        self.assertEqual(len(set(p.select(mask)) - set(p.select(mask, 0))) <= 50, True)
        with self.assertRaises(ValueError):
            rank(x, rs[:9])
        with self.assertRaises(ValueError):
            p.select(cap=101)
        with self.assertRaises(ValueError):
            p.select(np.zeros_like(mask))
        model = json.loads(
            (Path(__file__).parents[1] / "paircover/reliable.json").read_text()
        )
        self.assertEqual(model["features"], list(NAMES))
        a = features(stack(x, rs), jackknife(x))
        z = predict_features(a, -2, model["models"]["20"], 1)
        np.testing.assert_array_equal(z.scores["local"], z.scores["guarded"])
        z = predict_features(a, 50, model["models"]["20"], 0.1)
        np.testing.assert_array_equal(z.scores["local"], z.scores["guarded"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            rng = np.random.default_rng(324)
            root = Path(d)
            files = []
            for i in range(11):
                p = root / f"{i}.csv"
                pd.DataFrame(rng.normal(size=(304, 10))).to_csv(p)
                files.append(p)
            run(files[0], files[1:], root / "out")
            self.assertEqual(len(pd.read_csv(root / "out/shortlist.csv")), 100)
            self.assertEqual(len(pd.read_csv(root / "out/pairs.csv")), 44850)
            with self.assertRaises(ValueError):
                run(files[0], files[:10], root / "bad")
