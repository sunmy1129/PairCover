from shared import CACHE, DEV, refs, np, pd, OUT, save
from paircover.stability import split_reliability
from concurrent.futures import ProcessPoolExecutor


def sources(src, seed):
    rng = np.random.default_rng(seed)
    genes = src.index.intersection(refs()[0].index).sort_values()
    mat = src.loc[genes].values
    for _ in range(20):
        sub = mat[:, rng.permutation(mat.shape[1])[:20]]
        take = np.sort(np.argsort(-sub.var(1), kind="stable")[:300])
        yield genes[take], sub[take]


def run(i):
    task, g, *_ = DEV[i]
    src = pd.read_pickle(CACHE / g)
    return [
        dict(task=task, draw=d, reliability=split_reliability(x))
        for d, (_, x) in enumerate(sources(src, 202612200 + i))
    ]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([r for a in pool.map(run, range(len(DEV))) for r in a])
    save(df, "stability_dev")
    print(df.reliability.mean())
