"""Generate a compact local demonstration. No clinical data and no trained labels."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd


def main(out):
    out.mkdir(parents=True)
    rng = np.random.default_rng(254)
    genes = [f"G{i:03}" for i in range(320)]
    for i in range(11):
        n = 20 if i == 0 else 40
        blocks = rng.normal(size=(16, n))
        x = blocks[np.arange(320) // 20] + rng.normal(size=(320, n))
        name = "source" if not i else f"ref{i:02}"
        pd.DataFrame(x, index=genes).to_csv(out / (name + ".csv"), index_label="gene")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
