import unittest
import tempfile, json
from pathlib import Path
import numpy as np
import pandas as pd
from paircover import calibration as c
from paircover import risk
from paircover.calibrated_cli import run


class Calibration(unittest.TestCase):
    def test_identity(self):
        p = np.array([[0.1, 0.3, 0.6], [0.8, 0.1, 0.1]])
        np.testing.assert_allclose(p, c.transform(p, [dict(power=1, bias=[0, 0, 0])]))
        empty = c.transform(np.empty((0, 3)), c.load()["selected"])
        self.assertEqual(empty.shape, (0, 3))

    def test_malformed(self):
        for p in [[[0.3, 0.5, 0.6]], [[-1.0, 1, 1]], [[1, np.nan, 0]], [1, 0, 0]]:
            with self.assertRaises(ValueError):
                c.transform(p, c.load()["selected"])

    def test_probability_ensemble(self):
        p = np.array([[0, 0, 1], [1, 0, 0], [0.7, 0.2, 0.1]])
        f = c.load()
        q = c.transform(p, f["selected"])
        np.testing.assert_allclose(q.sum(1), 1)
        self.assertTrue(np.isfinite(q).all() and (q >= 0).all())
        self.assertTrue(set(risk.load()["projects"]).isdisjoint(f["projects"]))
        self.assertEqual(len(set(f["projects"])), 13)

    def test_calibrated_subset(self):
        rng = np.random.default_rng(70)
        for size in [0, 1, 10, 30]:
            p = rng.dirichlet([0.5, 2, 3], size=size)
            ix = risk.select(p)
            q, t = c.revise(p, ix, c.load())
            self.assertLessEqual(len(t), len(ix))
            self.assertLessEqual(np.ceil(q[t, 0] * 100).sum(), 100)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            rng = np.random.default_rng(988)
            files = []
            for i in range(11):
                path = f / (str(i) + ".csv")
                pd.DataFrame(
                    rng.normal(size=(310, 20)), index=["g" + str(j) for j in range(310)]
                ).to_csv(path, index_label="id")
                files.append(path)
            out = f / "outputs"
            available = f / "measured.txt"
            available.write_text("\n".join("g" + str(j) for j in range(288)))
            run(files[0], files[1:], out, available)
            info = json.loads((out / "diagnostics.json").read_text())

            def pairs(name):
                return set(map(tuple, pd.read_csv(out / (name + ".csv")).values))

            a = pairs("shortlist")
            b = pairs("original")
            r = pairs("ridge")
            self.assertEqual(len(a), 100)
            self.assertTrue((a - r) <= (b - r))
            self.assertEqual(len(a - r), info["retained"])
            self.assertLessEqual(info["estimated_harm_after"], 1 + 1e-10)
            self.assertTrue(all(int(g[1:]) < 288 for pair in a for g in pair))
            with self.assertRaises(FileExistsError):
                run(files[0], files[1:], out)
