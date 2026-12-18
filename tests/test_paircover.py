from pathlib import Path
import unittest, tempfile
from itertools import combinations
import numpy as np
import pandas as pd
from paircover import Config, shared, objective, discover, affinity, optimize
from paircover.cli import save, measure, read


def brute(q, m, cfg):
    m = m.copy()
    for i in range(len(m)):
        win = objective(q, m)
        row = m[i].copy()
        for r in range(cfg.max_memberships + 1):
            for labels in combinations(range(m.shape[1]), r):
                choice = m.copy()
                choice[i] = False
                if labels:
                    choice[i, list(labels)] = True
                if min(choice.sum(0)) < cfg.min_size:
                    continue
                v = objective(q, choice)
                if v > win + 1e-12:
                    win = v
                    row = choice[i]
        m[i] = row
    return m


class PairCoverTests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(11457)
        self.x = np.repeat(self.r.normal(size=(5, 90)), 10, axis=0) + self.r.normal(
            0, 0.48, (50, 90)
        )

    def test_coordinate_solver(self):
        for step in [1, 2]:
            for _ in range(4):
                x = self.r.normal(size=(20, 50))
                q = np.abs(np.corrcoef(x))
                init = np.repeat(np.eye(4, dtype=bool), 5, axis=0)
                init[14] = False
                if step == 2:
                    init[[2, 6, 11, 17], [3, 0, 1, 2]] = True
                cfg = Config(max_sweeps=1, min_size=3, max_memberships=step)
                exact = brute(q, init, cfg)
                actual, trace, _ = optimize(q, init, cfg)
                np.testing.assert_array_equal(exact, actual)
                self.assertAlmostEqual(trace[-1], objective(q, actual), 12)

    def test_trace_and_bounds(self):
        f = discover(self.x)
        self.assertEqual(f.status, "ok")
        self.assertTrue(f.converged)
        self.assertTrue((np.diff(f.trace) >= -1e-12).all())
        self.assertTrue((f.cover.sum(1) <= 2).all())
        self.assertTrue((f.cover.sum(0) >= 5).all())
        q, u, _, _, w = affinity(self.x)
        self.assertAlmostEqual(
            f.trace[-1], objective(((1 - w) * q + w * u) ** 1.5, f.cover), 11
        )
        self.assertEqual(f.moves[-1], 0)

    def test_pair_metric(self):
        x = self.r.normal(size=(10, 100))
        q = np.corrcoef(x)
        m = self.r.binomial(1, 0.3, (10, 4))
        ix = np.triu_indices(10, 1)
        self.assertAlmostEqual(
            np.corrcoef(q[ix], (m @ m.T > 0)[ix])[0, 1], objective(q, m), 12
        )
        self.assertTrue(np.isnan(objective(q, np.zeros((10, 0)))))
        self.assertTrue(np.isnan(objective(q, np.ones((10, 1)))))

    def test_signal(self):
        z = shared(discover(self.x).cover)
        truth = np.equal.outer(np.arange(50) // 10, np.arange(50) // 10)
        np.fill_diagonal(truth, False)
        self.assertGreater(2 * (truth & z).sum() / (z.sum() + truth.sum()), 0.95)

    def test_wide(self):
        x = np.tile(self.x, (3, 1)) + 0.1 * self.r.normal(size=(150, 90))
        self.assertEqual(discover(x).status, "ok")
        self.assertTrue(
            (discover(x, Config(max_memberships=1)).cover.sum(1) <= 1).all()
        )

    def test_invariances(self):
        x = self.x[:, ::-1] * self.r.choice([-3.0, 2.0], (50, 1)) + 8
        np.testing.assert_array_equal(
            shared(discover(x).cover), shared(discover(self.x).cover)
        )

    def test_external_initialization(self):
        a = discover(self.x)
        b = discover(self.x, initial=a.initial)
        np.testing.assert_array_equal(a.cover, b.cover)
        self.assertIsNone(b.cutoff)

    def test_null(self):
        self.assertEqual(discover(self.r.normal(size=(180, 128))).status, "no_spike")
        self.assertEqual(
            discover(np.tile(self.x[0], (50, 1))).status, "constant_affinity"
        )

    def test_invalid(self):
        for x in [np.ones((12, 16)), self.x[:5], self.x[:, :4], self.x * np.nan]:
            with self.assertRaises(ValueError):
                discover(x)
        with self.assertRaises(ValueError):
            Config(max_memberships=3)
        with self.assertRaises(ValueError):
            discover(self.x, initial=np.eye(50))
        with self.assertRaises(ValueError):
            discover(self.x, initial=np.ones((50, 3)))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f = d / "test.csv"
            df = pd.DataFrame(self.x, index=[f"{i:04}" for i in range(50)])
            df.to_csv(f)
            save(f, d / "one")
            with self.assertRaises(FileExistsError):
                save(f, d / "one")
            df.iloc[::-1, ::-1].to_csv(f)
            save(f, d / "two")
            self.assertEqual(
                (d / "one/membership.csv").read_bytes(),
                (d / "two/membership.csv").read_bytes(),
            )
            df.iloc[:35].to_csv(f)
            self.assertEqual(measure(d / "one/membership.csv", f)["mapped"], 35)
            f.write_text("id,y,y\nA,1,0\n")
            with self.assertRaises(ValueError):
                read(f, True)
            f.write_text("id,y\nA,1\nA,0\n")
            with self.assertRaises(ValueError):
                read(f, True)

    def test_experimental(self):
        from paircover.robust import adjust, robust

        _, info = adjust(self.x)
        self.assertFalse(info["pc_removed"])
        a = self.x.copy()
        a[:, 1] += 100
        b, info = adjust(a)
        self.assertTrue(info["pc_removed"])
        self.assertLess(np.abs(b[:, 1]).max(), 1)
        f, _ = robust(a)
        self.assertEqual(f.status, "ok")
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            pd.DataFrame(a).to_csv(p / "test.csv")
            r = save(p / "test.csv", p / "experiment", experimental=True)
            self.assertTrue(r["adjustment"]["pc_removed"])
            self.assertEqual(r["settings"]["power"], 2.0)

    def test_empty_csv(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            p = d / "x.csv"
            pd.DataFrame(np.tile(self.x[0], (15, 1))).to_csv(p)
            self.assertEqual(save(p, d / "empty")["modules"], 0)
            self.assertIsNone(measure(d / "empty/membership.csv", p)["score"])


if __name__ == "__main__":
    unittest.main()
