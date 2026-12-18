from pathlib import Path
import tempfile, json, unittest
import numpy as np
from paircover import objective, shared
from paircover.predict import (
    projected_statistics,
    calibrate,
    normalized,
    project,
    source_seed,
    stack,
    design,
    affinity,
    task,
    statistics,
    FEATURES,
)
from paircover.predict_cli import save
from paircover.cli import measure
from paircover.ranking import adjusted


class Predict(unittest.TestCase):
    def test_span(self):
        rng = np.random.default_rng(117)
        x = rng.normal(size=(150, 5))
        y = rng.normal(size=150)
        covers = rng.random((7, len(y))) > 0.65
        a, b, k = projected_statistics(x, y, covers)
        z = np.column_stack([normalized(v.astype(float)) for v in covers])
        d = z - z[:, 0:1]
        p = d @ np.linalg.pinv(d)
        np.testing.assert_allclose(a, x.T @ p @ x, atol=1e-10)
        np.testing.assert_allclose(b, x.T @ p @ y, atol=1e-10)
        c, e, r = projected_statistics(x, y, [*covers[::-1], covers[1]])
        self.assertEqual(k, r)
        np.testing.assert_allclose(c, a, atol=1e-10)
        np.testing.assert_allclose(e, b, atol=1e-10)
        a, b, k = projected_statistics(x, y, [covers[0], covers[0]])
        self.assertEqual(k, 0)

    def test_objective(self):
        rng = np.random.default_rng(57)
        q = stack(
            rng.normal(size=(25, 40)), [rng.normal(size=(25, 36)) for _ in range(4)]
        )
        b = rng.normal(size=len(FEATURES))
        u = affinity(q, b)
        v = design(q) @ b
        np.testing.assert_allclose(v, u[np.triu_indices(25, 1)])
        m = np.repeat(np.eye(5, dtype=bool), 5, axis=0)
        r = project(u, m)
        self.assertAlmostEqual(r.trace[-1], objective(u, r.cover))
        z = shared(r.cover)[np.triu_indices(25, 1)].astype(float)
        self.assertAlmostEqual(r.trace[-1], normalized(z) @ normalized(v))
        self.assertTrue(np.all(np.diff(r.trace) >= 0))
        ix = np.arange(25) % 5 != 0
        y = rng.normal(size=(ix.sum(), 29))
        c, p, k = task(q, ix, y, [r.cover, m])
        a, d = statistics(q, ix, y)
        np.testing.assert_allclose(c, np.column_stack([a, d]))
        np.testing.assert_allclose(
            calibrate([(c, p)] * 3, 0), np.linalg.solve(a + 0.1 * np.eye(len(d)), d)
        )
        np.testing.assert_allclose(
            affinity(q, b), affinity(q[[0, 3, 2, 4, 1]], b), atol=1e-12
        )

    def test_neighborhood(self):
        r = np.array([[1, 0.7, 0.3], [0.7, 1, 0.9], [0.3, 0.9, 1]])
        a = adjusted(r)
        self.assertAlmostEqual(a[0, 1], -0.1)
        self.assertAlmostEqual(a[0, 2], -0.5)
        self.assertEqual(a[1, 2], 0.0)
        with self.assertRaises(ValueError):
            adjusted(r, 0)
        with self.assertRaises(ValueError):
            stack(r, [r])
        with self.assertRaises(ValueError):
            calibrate([], 0)

    def test_cli(self):
        import sys

        sys.path.insert(0, str(Path("code").resolve()))
        from demo import main

        with tempfile.TemporaryDirectory() as f:
            data = Path(f)
            main(data)
            s, a, b, t = [
                data / (k + ".csv") for k in ["source", "one", "two", "target"]
            ]
            m = save(s, [a, b], data / "o")
            self.assertGreater(m["modules"], 1)
            self.assertTrue(np.isfinite(measure(data / "o/membership.csv", t)["score"]))
            with self.assertRaises(ValueError):
                save(s, [a, a], data / "bad")
            with self.assertRaises(FileExistsError):
                save(s, [a, b], data / "o")
