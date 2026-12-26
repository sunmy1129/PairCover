"""Single-block and equally sized negative-control models."""

from fit8 import *


def permuted(d, seed):
    x = d[list(ep.COLUMNS)].to_numpy(copy=True)
    rng = np.random.default_rng(seed)
    for ix in d.groupby("group", sort=False).indices.values():
        order = ix[np.argsort(-d.ridge.values[ix], kind="stable")]
        for segment in (order[:100], order[100:]):
            x[segment] = x[rng.permutation(segment)]
    return x


def run(name):
    d = augmented()
    if name.startswith("shadow"):
        d[list(ep.COLUMNS)] = permuted(d, int(name[6:]))
        add = list(ep.COLUMNS)
    elif name == "bank":
        add = list(ep.COLUMNS[6:16])
    elif name == "marginal":
        add = list(ep.COLUMNS[:16])
    elif name == "level":
        add = list(ep.COLUMNS[:2])
    elif name == "spread":
        add = list(ep.COLUMNS[2:6])
    else:
        raise ValueError(name)
    from fit_edges import train_model

    obj = train_model(d, list(m.SUPPORT) + add)
    (WORK / (name + ".json")).write_text(
        json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(name, flush=True)


NAMES = ["level", "spread", "bank", "marginal", "shadow703", "shadow709", "shadow719"]
if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "4"))) as pool:
        list(pool.map(run, NAMES))
