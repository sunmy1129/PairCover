"""Two-direction external replication. Aggregate repeated panels before inference."""

from experiment import *
from screen8 import studies, cohorts, refs
from concurrent.futures import ProcessPoolExecutor

COLUMNS = list(m.SUPPORT) + ["constant"]
I, J = ep.I, ep.J


def tasks8():
    roster = pd.read_csv(HERE / "results/studies.csv")
    return [
        (r.block, r.project, d, SEED + 2 * i + int(d == "ba"))
        for i, r in enumerate(roster.itertuples())
        for d in ("ab", "ba")
    ]


def design(task):
    block, project, direction, seed = task
    cohorts.PROCESSED = WORK
    src, tgt = [cohorts.read_cache(project, side) for side in direction]
    bank = [v.loc[src.index].values for v in refs()]
    rng = np.random.default_rng(seed)
    panels = []
    for j in range(20):
        s = src.values[:, rng.permutation(src.shape[1])[:20]]
        idx = np.sort(np.argsort(-s.var(1), kind="stable")[:300])
        genes = src.index[idx]
        ok = genes.isin(tgt.index)
        keep = ok[I] & ok[J]
        x = np.ascontiguousarray(s[idx])
        b = [np.ascontiguousarray(v[idx]) for v in bank]
        pool, F = budget.panel(x, b, keep)
        E = ep.features(x, b, pool)
        y = tgt.loc[genes[ok]].values
        a = abs(np.corrcoef(y))[np.triu_indices(len(y), 1)]
        assert np.isfinite(a).all() and len(a) == keep.sum() >= 2000
        rank = np.zeros(len(keep), int)
        order = np.flatnonzero(keep)[np.argsort(-a, kind="stable")]
        rank[order] = np.arange(1, len(order) + 1)
        panels.append(
            (
                block,
                project,
                direction,
                seed,
                j,
                len(a),
                pool,
                F[:, [m.NAMES.index(n) for n in COLUMNS]],
                E,
                rank[pool],
            )
        )
    print("Extracted", project, direction, flush=True)
    return panels


def save(data):
    blocks, projects, directions, seeds, draws, eligible, pools, F, E, ranks = zip(
        *data
    )
    np.savez_compressed(
        OUT / "external.npz",
        block=blocks,
        project=projects,
        direction=directions,
        seed=seeds,
        draw=draws,
        eligible=eligible,
        lengths=list(map(len, pools)),
        edge=np.concatenate(pools).astype("u2"),
        old=np.vstack(F),
        extra=np.vstack(E),
        rank=np.concatenate(ranks).astype("u2"),
    )


def panels():
    with np.load(OUT / "external.npz", allow_pickle=False) as a:
        edges, F, E, ranks = [a[k] for k in ("edge", "old", "extra", "rank")]
        info = list(
            zip(
                *[
                    a[k]
                    for k in (
                        "block",
                        "project",
                        "direction",
                        "seed",
                        "draw",
                        "eligible",
                    )
                ]
            )
        )
        offsets = np.r_[0, np.cumsum(a["lengths"])]
    assert (
        len(info) == len(tasks8()) * 20
        and len(edges) == len(F) == len(E) == len(ranks) == offsets[-1]
    )
    for (block, project, direction, seed, j, n), left, right in zip(
        info, offsets[:-1], offsets[1:]
    ):
        X = np.zeros((right - left, len(m.NAMES)))
        X[:, [m.NAMES.index(k) for k in COLUMNS]] = F[left:right, :]
        yield dict(block=block, project=project, direction=direction, draw=int(j)), int(
            seed
        ), int(n), edges[left:right], X, E[left:right], ranks[left:right]


def score(panel):
    ctx, seed, n, pool, F, E, ranks = panel
    assert (
        np.all(np.diff(pool.astype(int)) > 0) and ranks.min() >= 1 and ranks.max() <= n
    )
    r, c, q, prev = predict(F, E, seed * 20 + ctx["draw"])
    details = []
    lists = []
    for k in BUDGETS:
        rows, core, modes = measure(ctx, ranks, n, r, c, q, prev, k)
        details.extend(rows)
        if k is None:
            for key, idx in [
                ("ridge", core["ridge"]),
                *[
                    (name, modes[name][0])
                    for name in ("fixed", "simple", "admission", "matched31")
                ],
            ]:
                lists.append(
                    dict(**ctx, model=key, edges=" ".join(map(str, sorted(pool[idx]))))
                )
    return details, lists


def sensitivity(d, tables):
    roster = pd.read_csv(HERE / "results/studies.csv")
    platform = set(roster.loc[roster.platform_a != roster.platform_b, "project"])
    names = set(roster.project)
    rows = []
    for k, keep in [
        ("all", names),
        ("different_platforms", platform),
        ("same_platform", names - platform),
        ("exclude_salivary", names - {"Salivary"}),
        ("exclude_muscle", names - {"MuscleA", "MuscleB"}),
        (
            "both_at_least_25",
            set(roster.loc[(roster.n_a >= 25) & (roster.n_b >= 25), "project"]),
        ),
    ]:
        part = tables["studies"].query("budget=='natural'").copy()
        part = part[part.project.isin(keep)]
        if part.empty:
            continue
        avg = (
            part.groupby(["block", "model"])
            .mean(numeric_only=True)
            .groupby("model")
            .mean()
        )
        rows.append(
            dict(
                subset=k,
                blocks=part.block.nunique(),
                pairs=len(keep),
                hits=avg.loc["admission", "hits"] - avg.loc["simple", "hits"],
                shortfall=avg.loc["simple", "shortfall"]
                - avg.loc["admission", "shortfall"],
            )
        )
    return pd.DataFrame(rows)


def evaluation():
    with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "5"))) as pool:
        out = list(pool.map(score, panels(), chunksize=5))
    d = pd.DataFrame([v for first, _ in out for v in first])
    ledger = pd.DataFrame([v for _, last in out for v in last])
    tables = grouped(d)
    tables["tests"] = tests(tables["effects"])
    tables["sensitivity"] = sensitivity(d, tables)
    return dict(panels=d, lists=ledger, **tables)


if __name__ == "__main__":
    if "--score-only" not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "5"))) as pool:
            data = list(pool.map(design, tasks8()))
        save([row for batch in data for row in batch])
    tables = evaluation()
    write_tables("external_", tables)
    print(tables["tests"].head(4).to_string(index=False))
