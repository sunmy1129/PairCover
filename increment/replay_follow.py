"""Rebuild the public deployment lists independently from the processed matrices."""

from external8 import *
from screen_follow import tasks
from paircover import recruit


def one(task):
    block, project, direction, seed = task
    cohorts.PROCESSED = WORK
    src, tgt = [cohorts.read_cache(project, side) for side in direction]
    rng = np.random.default_rng(seed)

    def readtab(name):
        table = pd.read_csv(OUT / ("follow_" + name + ".csv.gz"))
        if name == "panels":
            table = table[table.budget == "natural"]
        return table[
            (table.project == project) & (table.direction == direction)
        ].set_index(["draw", "model"])

    lists = readtab("lists")
    tab = readtab("panels")
    for j in range(20):
        sub = src.iloc[:, rng.permutation(src.shape[1])[:20]]
        genes = sub.var(axis=1).nlargest(300).index.sort_values()
        ok = genes.isin(tgt.index)
        mask = ok[I] & ok[J]
        ans = recruit.shortlist(
            sub.loc[genes].values, [b.loc[genes].values for b in refs()], mask
        )
        r = tgt.loc[genes[ok]].T.corr().to_numpy()[np.triu_indices(ok.sum(), 1)]
        order = np.flatnonzero(mask)[np.argsort(-abs(r), kind="stable")]
        for key, field in [
            ("recruit", "chosen"),
            ("fixed", "fixed"),
            ("ridge", "baseline"),
        ]:
            idx = ans[field]
            assert " ".join(map(str, sorted(idx))) == lists.loc[(j, key), "edges"], (
                project,
                direction,
                j,
                key,
            )
            for den, metric in [(20, "hits"), (100, "strict")]:
                if den == 100 and key == "ridge":
                    continue
                expected = (
                    tab.loc[(j, key), metric]
                    if key != "ridge"
                    else tab.loc[(j, "recruit"), "ridge_hits"]
                )
                assert np.isin(idx, order[: len(order) // den]).sum() == expected, (
                    project,
                    direction,
                    j,
                    key,
                    metric,
                )
    print(project, direction, "passed", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "5"))) as p:
        list(p.map(one, tasks()))
