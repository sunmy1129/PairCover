"""Verify the fitted predictor and all development grid entries after refitting."""

from history_data import *
from paircover.budget import WEIGHTS
import json

if __name__ == "__main__":
    fit = json.loads((WORK / "heads.json").read_text())
    expected = json.loads((ROOT / "paircover/budget.json").read_text())
    assert fit == expected
    d = pd.read_csv(WORK / "search.csv")
    pd.testing.assert_frame_equal(
        d, pd.read_csv(HERE / "results/development.csv"), atol=1e-12, rtol=1e-12
    )
    assert tuple(d.loc[d.utility.idxmax(), ["retain", "recruit", "radius"]]) == WEIGHTS
    print("Both predictors and all", len(d), "development settings verified.")
