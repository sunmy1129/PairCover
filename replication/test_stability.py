import unittest

from core import np, shared
from stability import consensus_draws, correlation

from paircover.positive import signed


class ConsensusTest(unittest.TestCase):
    def test_centroid(self):
        h = np.repeat(np.eye(4, dtype=bool), 10, axis=0)
        h[0, 1] = True
        a, meta = consensus_draws(h, [np.roll(h, j, axis=1) for j in range(16)], 2)
        np.testing.assert_array_equal(shared(a), shared(h))
        self.assertAlmostEqual(meta["consensus"], 1.0)
        self.assertAlmostEqual(meta["mean_pair"], 1.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            consensus_draws(np.eye(9), [np.eye(9) for _ in range(9)], 1)

    def test_constant(self):
        x = np.random.default_rng(982).normal(size=(20, 22))
        x[-1, :] = 2
        q = correlation(x)
        np.testing.assert_allclose(q[-1, :], 0, atol=1e-13)
        np.testing.assert_allclose(q[:-1, :-1], signed(x[:-1]), atol=1e-13)


if __name__ == "__main__":
    unittest.main()
