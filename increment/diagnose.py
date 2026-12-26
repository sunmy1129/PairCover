"""Development diagnostics. All models learned without the held-out study fold."""

from fit8 import *
from tune import arrays


def summarize(d, prob, version="oof"):
    a = arrays(d, prob["original"])
    idx = np.zeros_like(a["y"], int)
    idx[a["valid"]] = np.arange(len(d))
    valid = a["valid"]

    def z(x):
        v = np.where(valid, x[idx], np.nan)
        return (v - np.nanmean(v, axis=1, keepdims=True)) / np.nanstd(
            v, axis=1, ddof=1, keepdims=True
        ).clip(0.01)

    def rank(x, mask):
        return np.argsort(
            np.argsort(-np.where(valid & mask, x, -np.inf), axis=1, kind="stable"),
            axis=1,
        )

    q = {k: z(p.mean(1)) for k, p in prob.items()}
    old = a["r"]
    base = (old * a["y"]).sum(1)
    result = []
    for k in [None, 5, 10, 20]:
        takes = a["k"][:, None] if k is None else k
        for alpha in (0, 0.25, 0.5, 0.75, 1):
            for key, p in q.items():
                center = (1 - alpha) * p + alpha * a["C"]
                keep = rank(center, old) < 100 - takes
                new = rank(center, ~old) < takes
                y = a["y"]
                h = ((keep | new) * y).sum(1)
                s = (base - h).clip(0)
                result.append(
                    [
                        "natural" if k is None else str(k),
                        alpha,
                        key,
                        h.mean(),
                        s.mean(),
                        (keep * y).sum(1).mean(),
                        (new * y).sum(1).mean(),
                        ((keep | new) * a["y1"]).sum(1).mean(),
                        (h - s).mean(),
                        (s > 0).mean(),
                    ]
                )
    df = pd.DataFrame(
        result,
        columns="budget weight model hits shortfall retained recruited strict utility below".split(),
    )
    df.to_csv(WORK / (version + ".csv"), index=False)
    print(df[df.budget == "natural"].round(4).to_string(index=False))
    print(
        df[(df.budget != "natural") & (df.weight == 0.25)]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    d = augmented()
    summarize(d, {k: oof(d, k) for k in VIEWS})
