"""Audit exported draw totals. Optionally exercise the independent public inference path."""

import sys
from shared import pd, np, json, OUT, refs
from cohorts import TASKS, read_cache
from paircover.tail import rank, load_model
from paircover.transfer import unit


def verify(export):
    cohort = pd.read_csv(OUT / "cohorts.csv")
    assert (
        len(cohort) == 12
        and not cohort[["repeated_id", "repeated_profile", "within_duplicates"]]
        .to_numpy()
        .any()
    )
    assert cohort.groupby("group").target_n.sum().to_dict() == dict(
        new=1416, replay=2742
    )
    assert len(export) == 12 * 20 * export.method.nunique()
    assert not export.duplicated(["project", "draw", "method"]).any()
    assert (export.strict <= export.hits).all() and export.hits.between(0, 100).all()
    assert set(export.project) == {v[1] for v in TASKS}
    model = load_model()
    assert json.loads((OUT / "tail.json").read_text()) == model
    dev = pd.read_csv(OUT / "development.csv")
    candidates = {
        f"{name}_{v}"
        for name in ["base", "old", "no_source", "no_bank", "full"]
        for v in (0, 0.25, 0.5, 0.75)
    }
    assert dev[dev.method.isin(candidates)].groupby(
        "method"
    ).hits.mean().idxmax() == model["model"] + "_" + str(model["ridge_fraction"])
    calibration = pd.read_csv(OUT / "calibration.csv")
    assert calibration.groupby("amount").utility.mean().idxmax() == model["amount"]
    np.testing.assert_allclose(
        calibration.utility, calibration.hits - 2 * calibration.loss
    )
    projects = pd.read_csv(OUT / "projects.csv").set_index(
        ["group", "project", "method"]
    )
    summary = pd.read_csv(OUT / "summary.csv").set_index(["group", "method"])
    for (group, task), part in export.groupby(["group", "project"]):
        h = part.pivot(index="draw", columns="method", values="hits")
        assert len(h) == 20
        for m in h:
            row = projects.loc[group, task, m]
            np.testing.assert_allclose(row.hits, h[m].mean())
            np.testing.assert_allclose(
                row.local_loss, (h.local - h[m]).clip(lower=0).mean()
            )
            np.testing.assert_allclose(row.local_decline, (h.local > h[m]).mean())
    stats = projects.groupby(level=[0, 2])[
        ["hits", "local_loss", "local_decline", "strict"]
    ].mean()
    np.testing.assert_allclose(
        summary.loc[stats.index, stats.columns].values, stats.values, atol=1e-9
    )
    tests = pd.read_csv(OUT / "contrasts.csv")
    for row in tests.itertuples():
        p = projects.loc[row.group]
        field = (
            "local_loss"
            if row.contrast in ("avoided_shortfall", "gate_vs_static_loss")
            else "local_decline"
            if row.contrast == "fewer_declines"
            else "hits"
        )
        x = p[field].unstack()
        diff = x[row.left] - x[row.right]
        np.testing.assert_allclose(row.mean, diff.mean(), atol=1e-10)
        np.testing.assert_allclose(
            row.loo_min, min(diff.drop(t).mean() for t in diff.index), atol=1e-10
        )
    assert tests.holm.notna().sum() == 3
    print(len(export), "method-draw rows,", len(tests), "contrasts audited", flush=True)


def extra_checks():
    from components import summarize as summarize_components
    from evaluate import summarize, contrasts
    from extension import ALL

    def read(name):
        return pd.read_csv(OUT / (name + ".csv"))

    def equal(df, name, keys):
        saved = read(name)
        pd.testing.assert_frame_equal(
            df.sort_values(keys).reset_index(drop=True),
            saved.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
            rtol=1e-9,
            atol=1e-10,
        )

    df = read("extra_draws")
    keys = ["group", "project", "draw"]
    a = read("draws")
    assert set(df.project) == {r[1] for r in ALL}
    assert len(df) == 18 * 20 * 11 and len(a) == 8640
    assert (df.groupby(["group", "project", "method"]).draw.nunique() == 20).all()
    assert df.stability.between(0, 1).all()
    assert not df.duplicated(keys + ["method"]).any()
    assert (df.strict <= df.hits).all() and df.hits.between(0, 100).all()
    assert read("extra_cohorts").target_n.sum() == 2358
    common = df.merge(a, on=keys + ["method"], validate="one_to_one")
    assert len(common) == 12 * 20 * 7
    for k in ["hits", "strict", "changed", "correlation"]:
        np.testing.assert_allclose(common[k + "_x"], common[k + "_y"], atol=1e-10)
    projects, summary = summarize(df)
    equal(projects, "extra_projects", ["group", "project", "method"])
    equal(summary, "extra_summary", ["group", "method"])
    equal(contrasts(a), "contrasts", ["group", "contrast"])
    z = read("components")
    assert len(z) == 360 and not z.duplicated(keys).any()
    p, s = summarize_components(z)
    equal(p, "component_projects", keys[:2])
    equal(s, "component_effects", ["group", "left", "right"])
    print(
        len(df),
        "extended method-draw rows including repeated controls,",
        len(s),
        "component contrasts audited",
        flush=True,
    )


def replay(args):
    i, t = args
    src, tgt = read_cache(t, "src"), read_cache(t, "tgt")
    idx = np.random.default_rng(9906270 + i).permutation(src.shape[1])[:20]
    x = src.iloc[:, idx]
    names = x.var(axis=1).nlargest(300).index.sort_values()
    values = x.loc[names].to_numpy()
    ref = [b.loc[names].to_numpy() for b in refs()]
    scores, _ = rank(values, ref)
    if (OUT / "extra_draws.csv").exists():
        from paircover.stability import adaptive

        scores["adaptive"], _ = adaptive(values, ref, scores)
    eligibility = names.isin(tgt.index)
    ii, jj = np.triu_indices(len(names), 1)
    keep = eligibility[ii] & eligibility[jj]
    corr = np.abs(np.corrcoef(tgt.loc[names[eligibility]].values))
    y = corr[np.triu_indices(len(corr), 1)]
    hits = set(np.argsort(-y, kind="stable")[: len(y) // 20].tolist())
    audit = pd.read_csv(OUT / ("draws.csv" if i < len(TASKS) else "extra_draws.csv"))
    audit = audit[(audit.project == t) & (audit.draw == 0)].set_index("method")
    for k, v in scores.items():
        m = "rank" if k == "unprotected" else k
        if k == "adaptive":
            audit = pd.read_csv(OUT / "extra_draws.csv")
            audit = audit[(audit.project == t) & (audit.draw == 0)].set_index("method")
        top = set(np.argsort(-v[keep], kind="stable")[:100].tolist())
        assert len(top & hits) == audit.loc[m, "hits"]
        np.testing.assert_allclose(
            unit(v[keep]) @ unit(y), audit.loc[m, "correlation"], atol=1e-9
        )
    print("Public estimator agrees on", t, flush=True)


if __name__ == "__main__":
    verify(pd.read_csv(OUT / "draws.csv"))
    if (OUT / "extra_draws.csv").exists() or (OUT / "components.csv").exists():
        extra_checks()
    if (OUT / "clean_draws.csv").exists():
        clean = pd.read_csv(OUT / "clean_draws.csv")
        assert len(clean) == 280 and not clean.duplicated(["task", "draw"]).any()
        a = pd.read_csv(OUT / "calibration.csv")
        b = pd.read_csv(OUT / "development.csv")
        np.testing.assert_array_equal(clean.protected, a[a.amount == 1].hits)
        np.testing.assert_array_equal(clean.ridge, b[b.method == "ridge"].hits)
        pd.testing.assert_frame_equal(
            clean.groupby("task").mean().drop(columns="draw"),
            pd.read_csv(OUT / "clean_projects.csv").set_index("task"),
            check_dtype=False,
        )
    if "--raw" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor

        tasks = TASKS
        if (OUT / "extra_draws.csv").exists():
            from extension import ALL

            tasks = ALL
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(replay, [(i, t[1]) for i, t in enumerate(tasks)]))
