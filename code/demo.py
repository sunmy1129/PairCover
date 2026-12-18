"""Generate CSV matrices for a small installation check."""

from pathlib import Path
from stress import sample
import pandas as pd
import sys


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    x, ref, y, *_ = sample(16)
    for label, z in zip(["source", "one", "two", "target"], [x, ref[0], ref[1], y]):
        pd.DataFrame(
            z,
            index=[f"G{j:03}" for j in range(len(z))],
            columns=[f"{label}{i:03}" for i in range(z.shape[1])],
        ).to_csv(dest / f"{label}.csv", index_label="gene", float_format="%.12g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
