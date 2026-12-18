"""Generate calibrated coefficients without access to test arrays."""

import numpy as np
import json
import pandas as pd
from data import spec, out
from develop import organs
from paircover.predict import calibrate, FEATURES


def make():
    models = {}
    rows = []
    with np.load(out / "contrast_moments.npz") as d:
        for n in [300, 1000]:
            for g in ["deployment"] + [i[0] for i in spec["pairs"]]:
                train = [x for x in organs if x != g]
                moments = [d[f"{h}_{n}"] for h in train]
                for label, eta, cols in [
                    ("Learn", 0, None),
                    ("Contrast", 4, None),
                    ("Two", 0, [0, 5]),
                ]:
                    b = calibrate(moments, eta, cols=cols)
                    rows.append(
                        dict(
                            organ=g,
                            size=n,
                            model=label,
                            calibration="|".join(train),
                            **dict(zip(FEATURES, b)),
                        )
                    )
                    if g == "deployment" and label == "Learn":
                        models[str(n)] = b.tolist()
    pd.DataFrame(rows).to_csv(out / "weights.csv", index=False, float_format="%.17g")
    with open("paircover/weights.json", "w") as f:
        json.dump(dict(features=FEATURES, weights=models), f, indent=2)


if __name__ == "__main__":
    make()
