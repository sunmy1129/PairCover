"""Exploratory two-by-two decomposition. The main decision remains unchanged."""

import numpy as np


def components(decision):
    """Return local candidate indices. Use decision['pool'][idx] for edge indices."""
    old = decision["old"]
    fixed = decision["keep"]
    learned = decision["selected"]
    result = {}
    for name, retained, incoming in [
        ("fixed", fixed, fixed),
        ("retain_only", learned, fixed),
        ("recruit_only", fixed, learned),
        ("proposed", learned, learned),
    ]:
        idx = np.flatnonzero(np.where(old, retained, incoming))
        if len(idx) != 100 or int((~old[idx]).sum()) != decision["k"]:
            raise ValueError("Different quotas or malformed membership")
        result[name] = idx
    return result
