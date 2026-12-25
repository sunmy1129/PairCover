"""Refit nested source reliability views without changing the selected model."""

from concurrent.futures import ProcessPoolExecutor
from shared import VIEWS, json, OUT
from paircover.tail import BASE
from train import train


def refit(name):
    cols = {
        "delete": BASE + (13, 14, 23),
        "robust": BASE + (21, 22, 24, 25, 35),
        "local_base": tuple(range(5)),
    }[name]
    VIEWS[name] = cols
    return train(name)


if __name__ == "__main__":
    names = ["local_base", "delete", "robust"]
    with ProcessPoolExecutor(3) as pool:
        views = dict(zip(names, pool.map(refit, names)))
    (OUT / "ablations.json").write_text(json.dumps(views, separators=(",", ":")) + "\n")
