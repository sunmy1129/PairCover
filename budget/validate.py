"""Fixed panel extraction and outcome evaluation for the matched-budget protocol."""

from history_data import *
from paircover import budget, matched
from input_pairs import studies, cohorts, refs
from scipy.stats import binomtest
from benchmark_new import stats
from concurrent.futures import ProcessPoolExecutor

I, J = m.I, m.J
SEED = 742916
BUDGETS = [None, 5, 10, 20]


def design(task):
    i, row = task
    name = row[0]
    cohorts.PROCESSED = WORK
    source, target = [cohorts.read_cache(name, s) for s in ("src", "tgt")]
    bank = [r.loc[source.index].values for r in refs()]
    gen = np.random.default_rng(SEED + i)
    rows = []
    for j in range(20):
        s = source.values[:, gen.permutation(source.shape[1])[:20]]
        idx = np.sort(np.argsort(-s.var(1), kind="stable")[:300])
        genes = source.index[idx]
        ok = genes.isin(target.index)
        mask = ok[I] & ok[J]
        pool, F = budget.panel(s[idx], [r[idx] for r in bank], mask)
        # The measurement mask and complete score design precede target ranking.
        y = target.loc[genes[ok]].values
        tr = np.abs(np.corrcoef(y))[np.triu_indices(len(y), 1)]
        assert np.isfinite(tr).all() and len(tr) == mask.sum() >= 2000
        order = np.flatnonzero(mask)[np.argsort(-tr, kind="stable")]
        ranks = np.zeros(len(I), int)
        ranks[order] = np.arange(1, len(order) + 1)
        rows.append((name, j, int(mask.sum()), F, pool, ranks[pool]))
    print(name, len(rows), "panels", flush=True)
    return rows


def save_design(groups):
    projects, draws, eligible, F, pool, ranks = zip(*groups)
    names = list(dict.fromkeys([*m.SUPPORT, "constant"]))
    np.savez_compressed(
        OUT / "design.npz",
        project=np.array(projects),
        draw=draws,
        eligible=eligible,
        lengths=[len(a) for a in F],
        features=np.vstack(F)[:, [m.NAMES.index(k) for k in names]],
        columns=np.array(names),
        pool=np.concatenate(pool).astype("u2"),
        rank=np.concatenate(ranks).astype("u2"),
    )


def inputs():
    with np.load(OUT / "design.npz", allow_pickle=False) as u:
        offsets = np.r_[0, np.cumsum(u["lengths"])]
        cols = [m.NAMES.index(k) for k in u["columns"]]
        F = np.zeros((offsets[-1], len(m.NAMES)))
        F[:, cols] = u["features"]
        ranks = u["rank"]
        pool = u["pool"]
        for name, j, n, a, b in zip(
            u["project"], u["draw"], u["eligible"], offsets[:-1], offsets[1:]
        ):
            yield name, j, n, F[a:b], pool[a:b], ranks[a:b]


def predict(F, fit, legacy):
    a, b = m.heads(F, fit)
    old = np.mean(m.heads(F, legacy), axis=0)
    r = F[:, m.NAMES.index("ridge")]
    c = F[:, m.NAMES.index("constant")]
    for count in BUDGETS:
        res = budget.scores(r, c, a, b, count)
        top = res["ridge"]
        k = res["k"]
        fixed = res["anchor"]

        def keep(v):
            return matched.constrained_order(v, top, k)

        z = budget.scores(r, c, a, b, k, (0.25, 0.25, 0.5))
        methods = dict(
            fixed=fixed,
            proposed=res["idx"],
            no_radius=keep(res["center"]),
            shared=z["idx"],
            matched45=keep(m.order((a + b) / 2, c)),
            matched31=keep(m.order(old, c)),
            recurrence=keep(a + b),
            absolute=keep(m.order(a, c)),
            relative=keep(m.order(b, c)),
            ridge_order=keep(r),
        )
        if count is None:
            # No cap for the original candidate ranking. Keep it separate from matched comparisons.
            methods["unrestricted"] = np.argsort(
                -m.order((a + b) / 2, c), kind="stable"
            )[:100]
            methods["ridge"] = top
        yield ("natural" if count is None else str(count)), res, methods


def evaluate():
    rows = []
    out_lists = []
    fit = budget.load()
    legacy = m.load()["support"]
    for project, draw, n, F, pool, ranks in inputs():
        assert (ranks >= 1).all() and (ranks <= n).all() and len(set(pool)) == len(pool)
        y = ranks <= n // 20
        strict = ranks <= n // 100
        for tag, res, methods in predict(F, fit, legacy):
            ridge = res["ridge"]
            fixed = res["anchor"]
            k = res["k"]
            h0 = y[ridge].sum()
            for key, idx in methods.items():
                assert len(idx) == 100 and len(np.unique(idx)) == 100
                new = idx[~res["old"][idx]]
                dropped = ridge[~np.isin(ridge, idx)]
                if key not in ("ridge", "unrestricted"):
                    assert len(new) == len(dropped) == k
                h = y[idx].sum()
                assert h == h0 + y[new].sum() - y[dropped].sum()
                assert max(h0 - h, 0) <= len(new)
                sta = y[idx[res["old"][idx]]].sum()
                rows.append(
                    dict(
                        project=project,
                        draw=draw,
                        budget=tag,
                        model=key,
                        quota=k,
                        changes=len(new),
                        hits=h,
                        strict=strict[idx].sum(),
                        shortfall=max(0, h0 - h),
                        below=int(h < h0),
                        retained_hits=sta,
                        new_hits=y[new].sum(),
                        lost=y[dropped].sum(),
                        differences=100 - res["keep"][idx].sum(),
                        eligible=n,
                        candidates=len(y),
                        proxy=res["proxy_bound"] if key == "proposed" else np.nan,
                    )
                )
                if tag == "natural" and key in ("ridge", "fixed", "proposed"):
                    out_lists.append(
                        [project, draw, key, " ".join(map(str, sorted(pool[idx])))]
                    )
    return pd.DataFrame(rows), pd.DataFrame(
        out_lists, columns=["project", "draw", "model", "edge_indices"]
    )


def summarize(d):
    p = (
        d.groupby(["project", "budget", "model"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="draw")
    )
    avg = p.groupby(["budget", "model"], as_index=False).mean(numeric_only=True)
    natural = p[p.budget == "natural"]

    def col(field):
        return natural.pivot(index="project", columns="model", values=field)

    h = col("hits")
    s = col("shortfall")
    effects = pd.DataFrame(
        dict(hits=h.proposed - h.fixed, shortfall=s.fixed - s.proposed)
    )
    for key in (
        "no_radius",
        "shared",
        "matched45",
        "matched31",
        "unrestricted",
        "ridge",
    ):
        effects["hits_vs_" + key] = h.proposed - h[key]
        effects["shortfall_vs_" + key] = s[key] - s.proposed
    for key in ("retained_hits", "new_hits", "strict"):
        w = col(key)
        effects[key] = w.proposed - w.fixed
    np.testing.assert_allclose(
        effects.retained_hits + effects.new_hits, effects.hits, atol=1e-10
    )
    tests = []
    for key in effects:
        v = effects[key].to_numpy()
        a = stats(v)
        nonzero = a["positive"] + a["negative"]
        ps = (
            binomtest(a["positive"], nonzero, p=0.5, alternative="greater").pvalue
            if nonzero
            else 1.0
        )
        tests.append(
            dict(endpoint=key, required=key in ["hits", "shortfall"], **a, sign_only=ps)
        )
    info = (
        pd.read_csv(HERE / "results/studies.csv")
        .set_index("project")
        .loc[effects.index]
    )
    rows = []
    for key, flag in [
        ("all", info.src_n > 0),
        ("cross_platform", info.source_platform != info.target_platform),
        ("same_platform", info.source_platform == info.target_platform),
        ("target_n_20", info.tgt_n >= 20),
        ("without_affiliated", info.index != "Synovium"),
        (
            "without_blood",
            ~info.index.isin(
                [
                    "Spondylitis",
                    "Monocytes",
                    "Coronary",
                    "Huntington",
                    "Parkinson",
                    "AML",
                ]
            ),
        ),
    ]:
        if np.sum(flag) > 0:
            rows.append(
                dict(
                    subset=key,
                    n=int(np.sum(flag)),
                    **effects.loc[flag].mean().to_dict(),
                )
            )
    return dict(
        performance=p,
        means=avg,
        effects=effects.reset_index(),
        tests=pd.DataFrame(tests),
        sensitivity=pd.DataFrame(rows),
    )


def run():
    with ProcessPoolExecutor(int(os.environ.get("BUDGET_JOBS", "5"))) as procs:
        batches = list(procs.map(design, enumerate(studies())))
    save_design([r for batch in batches for r in batch])
    d, idx = evaluate()
    for key, t in [("panels", d), ("lists", idx)]:
        t.to_csv(
            OUT / (key + ".csv.gz"),
            index=False,
            compression=dict(method="gzip", mtime=0),
            float_format="%.14g",
        )
    v = summarize(d)
    for key, t in v.items():
        t.to_csv(OUT / (key + ".csv"), index=False, float_format="%.14g")
    print(v["tests"].head(2).to_string(index=False))


if __name__ == "__main__":
    run()
