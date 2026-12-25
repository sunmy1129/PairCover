"""Refit local controls after the primary evaluation. No TCGA data are read."""

from concurrent.futures import ProcessPoolExecutor
from shared import VIEWS, json, OUT
from train import train


def refit(name):
    cols = {
        "local_delete": (13, 14, 23),
        "local_robust": (21, 22, 24, 25, 35),
    }
    VIEWS[name] = tuple(range(5)) + cols[name]
    return train(name)


if __name__ == "__main__":
    names = ["local_delete", "local_robust"]
    with ProcessPoolExecutor(2) as pool:
        views = dict(zip(names, pool.map(refit, names)))
    (OUT / "local_models.json").write_text(
        json.dumps(views, separators=(",", ":")) + "\n"
    )
