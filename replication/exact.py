"""Follow-up to limited swap mobility in SKCM. Enumerate all feasible alternative second labels."""

import sys
from core import Path, OUT, source, masks, old, objective, absolute, np, pd


def run(w, t):
    g = "melanoma"
    genes, _ = source(w, g, 300)
    h = masks(old(), g, 300, genes)["Learn"]
    with np.load(t / f"{g}_controls.npz") as z:
        first = z["Pruned"]
    with np.load(t / f"{g}_300.npz") as z:
        y = absolute(z["y"])
        ix = z["ix"]
    dual = np.where(h.sum(1) == 2)[0]
    p = first[dual].argmax(1)
    cols = np.where((h & ~first).any(0))[0]
    assert len(cols) == 3
    large, middle, small = sorted(
        cols, key=lambda k: (h & ~first)[:, k].sum(), reverse=True
    )
    # 54 labels of the largest secondary category have exactly 54 permitted hosts.
    must = dual[p != large]
    assert len(must) == (h & ~first)[:, large].sum() == 54
    left = dual[p == large]
    assert len(left) == 10 and (h & ~first)[:, small].sum() == 1
    outcomes = []
    for i in left:
        alt = first.copy()
        alt[must, large] = True
        alt[left[left != i], middle] = True
        alt[i, small] = True
        for axis in [0, 1]:
            np.testing.assert_array_equal(h.sum(axis), alt.sum(axis))
        outcomes.append((genes[i], np.array_equal(alt, h), objective(y, alt[ix])))
    data = pd.DataFrame(outcomes, columns=["gene", "observed", "score"])
    assert data.observed.sum() == 1
    data.to_csv(OUT / "melanoma_exact.csv", index=False)
    print(data.to_string(index=False))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
