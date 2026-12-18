"""Build comparators using only frozen GEO measurements and previously learned coefficients."""

from core import (
    Path,
    OUT,
    freeze,
    old,
    masks,
    ORGS,
    source,
    stack,
    affinity,
    weights,
    save_rows,
    csvzip,
    np,
    pd,
    objective,
)
from rivals import alternatives, primary
import sys


def run(w, t):
    freeze()
    t.mkdir(parents=True, exist_ok=True)
    d = old()
    rows = []
    metrics = []
    for g in ORGS:
        genes, x = source(w, g, 300)
        m = masks(d, g, 300, genes)
        a = affinity(stack(x[0], x[1:]), weights(g))
        ext = alternatives(m, x[0], a)
        ext["Pruned"] = primary(a, m["Learn"])
        for k, mask in ext.items():
            save_rows(rows, g, "geo", k, genes, mask)
            metrics.append(
                dict(
                    organ=g,
                    method=k,
                    modules=mask.any(0).sum(),
                    assigned=mask.any(1).sum(),
                    dual=(mask.sum(1) > 1).sum(),
                    train=objective(a, mask),
                )
            )
        np.savez(t / f"{g}_controls.npz", **ext)
        print(g, flush=True)
    csvzip(rows, OUT / "other_memberships.csv.gz")
    pd.DataFrame(metrics).to_csv(OUT / "control_training.csv", index=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
