"""Compare two result directories after a replay, ignoring only execution timing."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np


def verify(reference, candidate):
    for f in sorted(reference.iterdir()):
        if not f.name.endswith((".csv", ".csv.gz", ".json", ".npz")):
            continue
        other = candidate / f.name
        if f.suffix == ".json":
            import json

            assert json.loads(f.read_text()) == json.loads(other.read_text())
        elif f.suffix == ".npz":
            with np.load(f) as a, np.load(other) as b:
                assert set(a.files) == set(b.files)
                for k in a.files:
                    np.testing.assert_allclose(a[k], b[k], rtol=1e-8, atol=1e-10)
        else:

            def read(p):
                return pd.read_csv(p).drop(columns=["seconds"], errors="ignore")

            pd.testing.assert_frame_equal(
                read(f), read(other), check_exact=False, rtol=1e-8, atol=1e-10
            )
        print(f.name, "ok")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
