import unittest
from locked import np, verify_lock
from inference import holm, paired
from prepare_new import select
from evaluate_new import h100


class Confirm(unittest.TestCase):
    def test_agreement(self):
        from agreement import alignment_factor, mix_scores, unit

        x = np.arange(44850.0)
        y = np.sin(x)
        self.assertEqual(alignment_factor(x, x), 1.0)
        self.assertEqual(alignment_factor(x, -x), 0.0)
        np.testing.assert_allclose(mix_scores(x, y, 0.0), unit(y))
        np.testing.assert_allclose(mix_scores(x, y, 1.0), unit(x))
        self.assertAlmostEqual(
            alignment_factor(x, y), alignment_factor(x * 5 + 4, y * 3 + 1)
        )

    def test_reject_invalid_inputs(self):
        from agreement import alignment_factor, mix_scores

        x = np.arange(44850.0)
        for bad in [x[:-1], np.zeros_like(x), x * np.nan]:
            with self.assertRaises(ValueError):
                alignment_factor(x, bad)
        with self.assertRaises(ValueError):
            mix_scores(x, x, 1.001)

    def test_lock(self):
        verify_lock()

    def test_signflip(self):
        v = paired(np.ones(10))
        self.assertEqual(v["extreme"], 2)
        self.assertEqual(v["signflip"], 2 / 1024)
        self.assertEqual(v["sign_p"], 2 / 1024)
        self.assertEqual(paired([0] * 10)["signflip"], 1)
        self.assertEqual(paired([-1, 1, 1, -1])["signflip"], 1)
        self.assertEqual(paired([1, 0, 0, 1])["signflip"], 0.5)

    def test_multiplicity(self):
        np.testing.assert_allclose(holm([0.10, 0.03]), [0.10, 0.06])
        np.testing.assert_allclose(holm([0.03, 0.04]), [0.06, 0.06])
        np.testing.assert_allclose(holm([0.51, 0.89]), [1, 1])

    def test_duplicate_and_cell_lines(self):
        keep = select(
            "THYM",
            [""] * 3,
            [["tissue: Fresh Frozen Human Tumors"] * 2 + ["tissue: Cell Line"]],
            ["1", "1-Dupl.", "2"],
        )
        self.assertEqual(keep.tolist(), [True, False, False])
        keep = select(
            "TGCT",
            ["germ cell tumor"] * 3 + ["normal"],
            [[""] * 4],
            ["controls 001A 2", "controls 001B 2", "controls 002B 2", "norm"],
        )
        self.assertEqual(keep.tolist(), [True, False, True, False])

    def test_tie_and_tail(self):
        self.assertEqual(h100(np.zeros(2010), np.arange(2010)), 100)
        self.assertEqual(h100(np.zeros(2010), np.arange(2010)[::-1]), 0)
        self.assertEqual(h100(np.zeros(2010), np.roll(np.arange(2010), 3)), 97)


if __name__ == "__main__":
    unittest.main()
