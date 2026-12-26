from fit8 import *
from tune import arrays

d = augmented()
q = {k: oof(d, k) for k in VIEWS}
a = arrays(d, q["original"])
valid = a["valid"]
ind = np.zeros_like(valid, int)
ind[valid] = np.arange(len(d))
y = a["y"]
old = a["r"]


def z(x):
    v = np.where(valid, x[ind], np.nan)
    return (v - np.nanmean(v, axis=1, keepdims=True)) / np.nanstd(
        v, axis=1, ddof=1, keepdims=True
    ).clip(0.01)


def rank(x, mask):
    return np.argsort(
        np.argsort(-np.where(valid & mask, x, -np.inf), axis=1, kind="stable"), axis=1
    )


keep = rank(0.75 * a["Q"] + 0.25 * a["C"], old) < 100 - a["k"][:, None]
base = (old * y).sum(1)
rows = []
for i in range(5):
    for j in range(5 - i):
        k = 4 - i - j
        p = (q["original"] * i + q["source"] * j + q["extended"] * k).mean(1) / 4
        for w in [0, 0.25, 0.5]:
            new = rank((1 - w) * z(p) + w * a["C"], ~old) < a["k"][:, None]
            h = ((keep | new) * y).sum(1)
            loss = (base - h).clip(0)
            rows.append(
                [
                    i / 4,
                    j / 4,
                    k / 4,
                    w,
                    h.mean(),
                    loss.mean(),
                    (h - loss).mean(),
                    (loss > 0).mean(),
                ]
            )
tab = pd.DataFrame(
    rows, columns="original source extended w hits shortfall utility below".split()
)
print(
    tab.sort_values("utility", ascending=False).round(4).head(8).to_string(index=False)
)
if "--write" in sys.argv:
    tab.to_csv(OUT / "selection.csv", index=False)
pd.testing.assert_frame_equal(
    tab, pd.read_csv(OUT / "selection.csv"), rtol=1e-10, atol=1e-10
)
np.testing.assert_array_equal(
    tab.loc[tab.utility.idxmax(), ["original", "source", "extended", "w"]], [0, 0, 1, 0]
)
