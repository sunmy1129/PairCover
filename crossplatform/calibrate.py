"""Use previously explored GEO comparisons only for model and risk selection."""

from concurrent.futures import ProcessPoolExecutor
from shared import (
    pd,
    json,
    OUT,
    DEV,
    geo,
    top,
    RC1,
    save,
    alignment,
    concordance,
)
from develop import fast, fitted
from paircover.tail import combine, protected

GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def choose():
    table = pd.read_csv(OUT / "development.csv")
    scores = table.groupby("method").hits.mean()
    opt = max(
        (
            (name, a)
            for name in ["base", "old", "no_source", "no_bank", "full"]
            for a in [0, 0.25, 0.5, 0.75]
        ),
        key=lambda k: scores[f"{k[0]}_{k[1]}"],
    )
    return opt


def calibrate(arg):
    i, (key, a) = arg
    task, g = geo(i, False)
    rows = []
    for d, names, q, x, keep, y, order in g:
        z = alignment(q[0], q[1:].mean(0))
        f = concordance(q[0], q[1:].mean(0))
        local = fast(x, "local")
        transfer = combine(fast(x, key), x[:, :13] @ RC1["ridge"], a)

        def hits(v):
            return int((order[top(v[keep])] < len(order) // 20).sum())

        h = hits(local)
        for t in GRID:
            v, r = protected(transfer, local, z, f, t)
            result = hits(v)
            loss = max(0, h - result)
            rows.append(
                dict(
                    task=task,
                    draw=d,
                    amount=t,
                    retention=r,
                    hits=result,
                    local=h,
                    loss=loss,
                    utility=result - 2 * loss,
                )
            )
    print("risk", task, flush=True)
    return rows


if __name__ == "__main__":
    choice = choose()
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(
            [
                row
                for rows in pool.map(calibrate, [(i, choice) for i in range(len(DEV))])
                for row in rows
            ]
        )
    save(df, "calibration")
    means = df.groupby("amount")[["hits", "loss", "utility", "retention"]].mean()
    print(choice, means.round(5))
    t = float(means.utility.idxmax())
    sel = dict(
        model=choice[0],
        ridge_fraction=choice[1],
        amount=t,
        constant=float(means.loc[t, "retention"]),
    )
    (OUT / "choice.json").write_text(json.dumps(sel, indent=2) + "\n")
    fit = fitted()
    fit["experts"] = {k: fit["experts"][k] for k in ("local", choice[0])}
    fit.update(sel)
    (OUT / "tail.json").write_text(json.dumps(fit, separators=(",", ":")) + "\n")
