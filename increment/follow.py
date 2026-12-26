"""A separate frozen test of learned admission with fixed retention."""

import external8 as ex
from external8 import design, COLUMNS, ProcessPoolExecutor
from common8 import *
from experiment import adm, stat, write_tables
from screen_follow import tasks, roster
from paircover import recruit
from functools import lru_cache


def extract(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        data = [t for chunk in pool.map(design, tasks()) for t in chunk]
    (
        blocks,
        projects,
        directions,
        seeds,
        draws,
        eligible,
        pools,
        features,
        extra,
        ranks,
    ) = zip(*data)
    np.savez_compressed(
        OUT / "follow.npz",
        block=blocks,
        project=projects,
        direction=directions,
        seed=seeds,
        draw=draws,
        eligible=eligible,
        lengths=list(map(len, pools)),
        edge=np.concatenate(pools).astype("u2"),
        old=np.vstack(features),
        extra=np.vstack(extra),
        rank=np.concatenate(ranks).astype("u2"),
    )


def inputs():
    with np.load(OUT / "follow.npz", allow_pickle=False) as a:
        offsets = np.r_[0, np.cumsum(a["lengths"])]
        edge, F, E, ranks = [a[k] for k in ("edge", "old", "extra", "rank")]
        info = list(
            zip(
                *(
                    a[k]
                    for k in (
                        "block",
                        "project",
                        "direction",
                        "seed",
                        "draw",
                        "eligible",
                    )
                )
            )
        )
    assert len(F) == len(E) == len(edge) == len(ranks) == offsets[-1]
    assert [tuple(row[:5]) for row in info] == [
        (*t, j) for t in tasks() for j in range(20)
    ]
    for (block, name, direction, seed, j, n), l, h in zip(info, offsets, offsets[1:]):
        X = np.zeros((h - l, len(m.NAMES)))
        X[:, [m.NAMES.index(k) for k in COLUMNS]] = F[l:h]
        assert 0 < min(ranks[l:h]) <= max(ranks[l:h]) <= n and np.all(
            np.diff(edge[l:h].astype(int)) > 0
        )
        yield dict(
            block=block, project=name, direction=direction, draw=int(j)
        ), n, edge[l:h], X, E[l:h], ranks[l:h]


@lru_cache(maxsize=1)
def fit():
    return m.load()["support"]


def score(t):
    ctx, n, pool, F, E, ranks = t
    r, c = [F[:, m.NAMES.index(k)] for k in ("ridge", "constant")]
    p = np.mean(m.heads(F, fit()), axis=0)
    a, b = [adm.estimates(F, E, adm.load()[k]) for k in ("original", "extended")]
    y = ranks <= n // 20
    strict = ranks <= n // 100
    rows = []
    lists = []
    for count in [None, 5, 10, 20]:
        q = recruit.decide(r, c, p, count)
        z, top, k = q["old"], q["ridge"], q["k"]

        def hybrid(inside, outside):
            return matched.constrained_order(np.where(z, inside, outside), top, k)

        first = adm.decide(r, c, a, b, k)
        modes = dict(
            fixed=q["anchor"],
            recruit=q["idx"],
            both=q["both"],
            retention=hybrid(m.order(p, c), c),
            ridge_in=hybrid(c, r),
            simple_in=hybrid(c, a),
            extended_in=hybrid(c, b),
            simple=first["simple"],
            admission=first["idx"],
        )
        same = set(q["anchor"][z[q["anchor"]]])
        for model, idx in modes.items():
            assert len(set(idx)) == 100 and (~z[idx]).sum() == k
            if model in ("recruit", "ridge_in", "simple_in", "extended_in"):
                assert set(idx[z[idx]]) == same
            hits = int(y[idx].sum())
            old = int(y[top].sum())
            rows.append(
                dict(
                    **ctx,
                    budget="natural" if count is None else str(k),
                    model=model,
                    quota=k,
                    eligible=n,
                    ridge_hits=old,
                    hits=hits,
                    strict=int(strict[idx].sum()),
                    shortfall=max(0, old - hits),
                    below=int(hits < old),
                    retained=int(y[idx[z[idx]]].sum()),
                    new_hits=int(y[idx[~z[idx]]].sum()),
                )
            )
        assert (
            rows[-9]["hits"] + rows[-7]["hits"] == rows[-8]["hits"] + rows[-6]["hits"]
        )
        if count is None:
            for model, idx in [("ridge", top), *modes.items()]:
                lists.append(
                    dict(
                        **ctx, model=model, edges=" ".join(map(str, sorted(pool[idx])))
                    )
                )
    return rows, lists


def tables(jobs):
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(score, inputs(), chunksize=8))
    tab = pd.DataFrame([r for part, _ in results for r in part])
    frames = {
        "panels": tab,
        "lists": pd.DataFrame([r for _, part in results for r in part]),
    }
    for col, tag, keys in [
        ("draw", "directions", ["block", "project", "direction"]),
        ("direction", "studies", ["block", "project"]),
        ("project", "blocks", ["block"]),
        ("block", "means", []),
    ]:
        tab = (
            tab.drop(columns=col)
            .groupby(keys + ["budget", "model"], as_index=False)
            .mean(numeric_only=True)
        )
        frames[tag] = tab
    blk = frames["blocks"].query("budget=='natural'")
    h = blk.pivot(index="block", columns="model", values="hits")
    s = blk.pivot(index="block", columns="model", values="shortfall")
    v = pd.DataFrame(
        dict(
            hits=h.recruit - h.fixed,
            ridge_in=h.recruit - h.ridge_in,
            loss=s.fixed - s.recruit,
            vs_both=h.recruit - h.both,
            loss_vs_both=s.both - s.recruit,
            vs_simple_in=h.recruit - h.simple_in,
            vs_extended_in=h.recruit - h.extended_in,
            vs_simple=h.recruit - h.simple,
            vs_admission=h.recruit - h.admission,
            extra=h.admission - h.simple,
            extra_loss=s.simple - s.admission,
        )
    )
    np.testing.assert_allclose(v.extra, h.extended_in - h.simple_in, atol=1e-10)
    np.testing.assert_allclose(v.hits, h.both - h.retention, atol=1e-10)
    frames["effects"] = v.reset_index()
    tests = []
    running = 0
    gate = True
    for j, key in enumerate(v):
        row = stat(v[key], True)
        if j < 3:
            running = max(running, row["one_sided"])
            row.update(
                stage=j + 1,
                adjusted=running,
                status=(
                    ("passed" if running <= 0.025 else "failed")
                    if gate
                    else "not reached"
                ),
            )
            gate = running <= 0.025
        else:
            row.update(status="descriptive")
        tests.append(dict(endpoint=key, **row))
    frames["tests"] = pd.DataFrame(tests)
    return frames


if __name__ == "__main__":
    jobs = int(os.environ.get("INC_JOBS", "5"))
    if "--verify" not in sys.argv and "--score-only" not in sys.argv:
        extract(jobs)
    frames = tables(jobs)
    if "--verify" in sys.argv:
        for name, t in frames.items():
            path = OUT / (
                "follow_"
                + name
                + (".csv.gz" if name in ("panels", "lists") else ".csv")
            )
            pd.testing.assert_frame_equal(
                t, pd.read_csv(path), check_dtype=False, atol=1e-10, rtol=1e-10
            )
        for row in frames["tests"].itertuples():
            values = np.array([0.0])
            for d in frames["effects"][row.endpoint]:
                values = np.r_[values, values + d]
            assert len(values) == row.total and (values <= 5e-11).sum() == row.right
        print(len(frames["panels"]), "rows,", len(frames["lists"]), "lists checked")
    else:
        write_tables("follow_", frames)
    print(frames["tests"].round(6).to_string(index=False))
