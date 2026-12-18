import numpy as np
import unittest
from pathlib import Path
import tempfile
from itertools import combinations
from paircover import objective, shared
from paircover.consensus import (
    Consensus,
    solve,
    discover,
    core,
    layers,
    fit,
    lower_score,
)
from paircover.consensus_cli import save
from paircover.cli import measure, read


def brute(q, m, cfg):
    n, k = m.shape
    z = m.copy()
    h = int(np.ceil((len(q) - 1) * cfg.tail))
    offset = (
        np.asarray([objective(a, m) for a in q]) if cfg.anchored else np.zeros(len(q))
    )

    def value(b):
        g = np.array([objective(v, b) for v in q]) - offset
        worst = np.mean(sorted(g[1:])[:h])
        if cfg.anchored and worst < -1e-12:
            return -np.inf
        return (1 - cfg.reference_weight) * g[0] + cfg.reference_weight * worst

    current = value(z)
    options = [s for r in range(cfg.memberships + 1) for s in combinations(range(k), r)]
    for _ in range(cfg.sweeps):
        for i in range(n):
            best = None
            high = -np.inf
            for ids in options:
                v = z.copy()
                v[i] = False
                v[i, list(ids)] = True
                if v.sum(0).min() < cfg.min_size:
                    continue
                s = value(v)
                if s > high:
                    high = s
                    best = v
            if high > current + 1e-12:
                z = best
                current = high
    return z, current


class TestConsensus(unittest.TestCase):
    def test_exact_moves(self):
        rng = np.random.default_rng(15)
        for h in (1, 2):
            for anchored in (True, False):
                q = rng.random((5, 15, 15))
                q = (q + q.transpose(0, 2, 1)) * 0.5
                m = np.repeat(np.eye(3, dtype=bool), 5, axis=0)
                if h == 2:
                    m[1, 1] = m[2, 1] = m[5, 2] = m[8, 0] = True
                m[3] = False
                cfg = Consensus(min_size=3, sweeps=2, memberships=h, anchored=anchored)
                expected, s = brute(q, m, cfg)
                a = solve(q, m, cfg)
                np.testing.assert_array_equal(a.cover, expected)
                self.assertAlmostEqual(s, a.trace[-1])
                self.assertTrue(np.all(np.diff(a.trace) >= 0))

    def test_tail_certificate(self):
        rng = np.random.default_rng(8)
        m = np.repeat(np.eye(4, dtype=bool), 8, axis=0)
        q = rng.random((8, 32, 32))
        q = (q + q.transpose(0, 2, 1)) * 0.5
        result = solve(q, m)
        diff = result.correlations - np.array([objective(v, m) for v in q])
        vals = [np.mean(sub) for sub in combinations(diff[1:], result.tail_count)]
        self.assertGreaterEqual(min(vals), -1e-12)
        self.assertAlmostEqual(min(vals), lower_score(diff, 1.0, result.tail_count))
        np.testing.assert_array_equal(
            result.cover, solve(q[[0, 4, 3, 1, 7, 2, 5, 6]], m).cover
        )

    def test_not_mean(self):
        # Two modules each of size ten. Two partitions tie on the mean, differ on worst gains.
        g = np.arange(20) // 5
        a = np.equal.outer(g // 2, [0, 1])
        b = np.equal.outer(g % 2, [0, 1])
        q = np.full((20, 20), 0.5)
        for u, v in combinations(range(4), 2):
            val = float((u, v) in [(0, 1), (2, 3), (0, 2)])
            q[np.ix_(g == u, g == v)] = q[np.ix_(g == v, g == u)] = val
        gains = np.array(
            [
                0.0,
                objective(q, a) - objective(q, b),
                objective(1 - q, a) - objective(1 - q, b),
            ]
        )
        self.assertAlmostEqual(lower_score(gains, 1.0, 2), 0.0)
        self.assertLess(lower_score(gains, 1.0, 1), -0.5)

    def test_inputs(self):
        rng = np.random.default_rng(177)
        x = rng.standard_normal((100, 150))
        refs = [rng.standard_normal(x.shape) for _ in range(2)]
        self.assertEqual(discover(x, refs).status, "no_spike")
        with self.assertRaises(ValueError):
            layers(x, refs[:1])
        with self.assertRaises(ValueError):
            layers(x, [x[1:], x])
        with self.assertRaises(ValueError):
            layers(x, [x, np.zeros_like(x)])
        with self.assertRaises(ValueError):
            Consensus(reference_weight=-1)
        with self.assertRaises(ValueError):
            Consensus(tail=0)
        with self.assertRaises(ValueError):
            Consensus(power=0)
        with self.assertRaises(ValueError):
            fit(np.full((2, 5, 5), 0.8))
        with self.assertRaises(ValueError):
            core(np.array([0.7]))

    def test_signed(self):
        from paircover.positive import signed, project, discover as pos

        rng = np.random.default_rng(87)
        x = rng.normal(size=(24, 80))
        x[1] = -x[0]
        self.assertAlmostEqual(signed(x)[0, 1], -1)
        self.assertEqual(project(-np.eye(8)).status, "no_informative_seed")
        with self.assertRaises(ValueError):
            pos(x, [x])
        with self.assertRaises(ValueError):
            signed(np.ones((8, 9)))

    def test_cli(self):
        base = Path("example/consensus")
        s, a, b, t = [base / (v + ".csv") for v in ("source", "ref1", "ref2", "target")]
        with tempfile.TemporaryDirectory() as tmp:
            o = Path(tmp) / "out"
            info = save(s, [a, b], o, include_positive=True)
            self.assertGreater(info["Positive"]["modules"], 1)
            self.assertTrue((o / "Positive.csv").is_file())
            for k in ("Transfer", "Mean", "Core"):
                self.assertGreater(info[k]["modules"], 1)
                self.assertGreaterEqual(info[k]["tail_gain"], -1e-10)
                m = read(o / (k + ".csv"), membership=True).values
                self.assertTrue(shared(m).any())
                self.assertTrue(np.isfinite(measure(o / (k + ".csv"), t)["score"]))
            with self.assertRaises(FileExistsError):
                save(s, [a, b], o)
            with self.assertRaises(ValueError):
                save(s, [a, a], Path(tmp) / "other")
