import unittest
import numpy as np
from paircover.predict import stack
from paircover.transfer import unit
from paircover.tail import (
    COLUMNS,
    SRC,
    measure,
    load_model,
    protected,
    combine,
    probability,
    rank,
)


class TestTailRanking(unittest.TestCase):
    def test_neighbour_exclusion(self):
        rng = np.random.default_rng(117)
        mat = rng.normal(size=(19, 20))
        q = stack(mat, [rng.normal(size=(19, 30)) for _ in range(10)])
        x = measure(mat, q)
        self.assertEqual(x.shape, (171, len(COLUMNS)))
        src, mean = q[0], q[1:].mean(0)
        for k, (i, j) in enumerate(zip(*np.triu_indices(19, 1))):
            m = np.ones(19, bool)
            m[[i, j]] = False

            def cos(a, b):
                u = src[a, m]
                v = mean[b, m]
                return (u @ v) / np.linalg.norm(u) / np.linalg.norm(v)

            self.assertAlmostEqual(
                x[k, 30], np.sign(src[i, j]) * (cos(i, j) + cos(j, i)) / 2, places=10
            )
            self.assertAlmostEqual(x[k, 34], cos(i, i) + cos(j, j), places=10)

    def test_local_information(self):
        rng = np.random.default_rng(20)
        src = rng.normal(size=(40, 20))

        def features():
            return measure(
                src, stack(src, [rng.normal(size=(40, 15)) for _ in range(10)])
            )

        x, y = features(), features()
        np.testing.assert_allclose(x[:, SRC], y[:, SRC], atol=1e-14)
        fit = load_model()["experts"]["local"]
        np.testing.assert_array_equal(probability(x, fit), probability(y, fit))

    def test_contraction(self):
        rng = np.random.default_rng(134)
        a, b, c = rng.normal(size=(3, 500))
        mix = combine(a, b, 0.5)
        np.testing.assert_allclose(mix, unit(unit(a) + unit(b)), atol=1e-14)
        np.testing.assert_allclose(protected(mix, c, 1, 0.99, 1)[0], unit(c))
        np.testing.assert_allclose(protected(mix, c, 20, 1, 1)[0], unit(mix))
        self.assertAlmostEqual(protected(mix, c, 20, 0.75, 1)[1], 0.50)
        with self.assertRaises(ValueError):
            protected(mix, c, 1, 1.1, 1)

    def test_deploy(self):
        rng = np.random.default_rng(333)
        a = rng.normal(size=(300, 20))
        refs = [rng.normal(size=(300, 15)) for _ in range(10)]
        with self.assertRaises(ValueError):
            rank(a[:, :19], refs)
        with self.assertRaises(ValueError):
            rank(a, refs[:9])
        result, meta = rank(a, refs)
        self.assertEqual(len(result["protected"]), 44850)
        self.assertTrue(0 <= meta["retention"] <= 1)
        for vec in result.values():
            self.assertTrue(np.isfinite(vec).all())
        v = (
            meta["retention"] * unit(result["unprotected"])
            + (1 - meta["retention"]) * result["local"]
        )
        np.testing.assert_allclose(v, result["protected"], atol=1e-14)


class TestStability(unittest.TestCase):
    def test_split_reliability(self):
        from paircover.stability import split_reliability

        rng = np.random.default_rng(73)
        noise = rng.normal(size=(300, 20))
        value = split_reliability(noise)
        self.assertEqual(split_reliability(noise), value)
        self.assertTrue(0 <= value <= 1)
        strong = rng.normal(size=(30, 20)).repeat(10, axis=0) + noise * 0.01
        self.assertGreater(split_reliability(strong), value)
        with self.assertRaises(ValueError):
            split_reliability(strong[:, :-1])

    def test_mix_endpoints(self):
        from paircover.stability import mix

        a, b, c = np.random.default_rng(11).normal(size=(3, 200))
        np.testing.assert_allclose(mix(a, b, c, 1), unit(a))
        np.testing.assert_allclose(mix(a, b, c, 0), unit(unit(b) + unit(c)))
        with self.assertRaises(ValueError):
            mix(a, b, c, -1)

    def test_cli_keeps_primary_order(self):
        import tempfile
        import pandas as pd
        from paircover.tail_cli import run
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(1007)
            idx = [f"g{i:03d}" for i in range(300)]
            files = [root / f"m{i}.csv" for i in range(11)]
            for path in files:
                pd.DataFrame(rng.normal(size=(300, 20)), index=idx).to_csv(
                    path, index_label="gene"
                )
            run(files[0], files[1:], root / "primary")
            run(files[0], files[1:], root / "extended", include_stability=True)
            a = pd.read_csv(root / "primary/shortlist.csv")
            b = pd.read_csv(root / "extended/shortlist.csv")
            pd.testing.assert_frame_equal(a, b[a.columns])
            alt = pd.read_csv(root / "extended/exploratory_shortlist.csv")
            self.assertListEqual(list(alt.adaptive_rank), list(range(1, 101)))
            self.assertFalse((root / "primary/exploratory_shortlist.csv").exists())
