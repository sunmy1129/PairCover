import unittest
import numpy as np
from paircover import risk, conditional as model


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.fit = model.load()
        self.rng = np.random.default_rng(328)

    def test_empty(self):
        f = np.empty((0, len(model.KEYS)))
        p = np.empty((0, 3))
        base, q = model.forecast(f, p, self.fit)
        self.assertEqual(q.shape, (0, 3))
        self.assertEqual(len(model.guarded(base, q)[0]), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            model.forecast(
                np.full((1, len(model.KEYS)), np.nan),
                np.array([[0.2, 0.6, 0.2]]),
                self.fit,
            )
        with self.assertRaises(ValueError):
            model.forecast(np.zeros((1, len(model.KEYS))), np.ones((1, 3)), self.fit)

    def test_bounds(self):
        for n in (1, 5, 12, 37, 70):
            for _ in range(5):
                base = self.rng.dirichlet([1, 2, 2], n)
                q = self.rng.dirichlet([1, 2, 1], n)
                pick, w, decision = model.guarded(base, q)
                self.assertLessEqual(len(pick), 10)
                self.assertLessEqual(np.ceil(decision[pick, 0] * 100).sum(), 100)
                val = base[:, 2] - base[:, 0]
                self.assertGreaterEqual(
                    val[pick].sum() + 1e-12, 0.9 * val[risk.select(base)].sum()
                )
                np.testing.assert_allclose(decision, w * q + (1 - w) * base)

    def test_backoff(self):
        base = np.array([[0.1, 0.1, 0.8], [0.8, 0.1, 0.1]])
        idx, w, _ = model.guarded(base, base[::-1])
        self.assertLess(w, 1)
        self.assertEqual(list(idx), [0])

    def test_order(self):
        x = self.rng.normal(size=(25, len(model.KEYS)))
        raw = self.rng.dirichlet([1, 2, 1], 25)
        p, q = model.forecast(x, raw, self.fit)
        np.testing.assert_allclose(q.sum(axis=1), 1.0)
        self.assertTrue(np.all(q >= 0))
        np.testing.assert_allclose(
            q[::-1], model.forecast(x[::-1], raw[::-1], self.fit)[1]
        )

    def test_design_states(self):
        # A higher old-only state means loss. A higher new-only state means gain.
        h = self.fit["heads"][0]
        z = model.design(np.asarray(h["center"])[None, :], h)
        np.testing.assert_equal(z.shape, (1, 4, len(h["coef"])))
        np.testing.assert_equal(z[0, :, 0], [-4, 0, 0, 4])

    def test_zero_value(self):
        p = np.array([[0.12, 0.8, 0.08], [0.3, 0.6, 0.1]])
        self.assertEqual(len(model.guarded(p, p)[0]), 0)

    def test_cli_on_bundled_data(self):
        from paircover.conditional_cli import run
        import tempfile, json, csv
        from pathlib import Path

        demo = Path(__file__).resolve().parents[1] / "calibrated/example"
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "predictions"
            args = (demo / "source.csv", sorted(demo.glob("ref*.csv")), output)
            run(*args)
            for method in ["ridge", "pooled", "shortlist"]:
                with (output / (method + ".csv")).open() as f:
                    self.assertEqual(len(set(map(tuple, list(csv.reader(f))[1:]))), 100)
            record = json.loads((output / "diagnostics.json").read_text())
            self.assertGreaterEqual(
                record["pooled_value_chosen"] + 1e-10, 0.9 * record["pooled_value"]
            )
            with self.assertRaises(FileExistsError):
                run(*args)
