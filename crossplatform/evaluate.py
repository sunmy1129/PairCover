"""Evaluate a single immutable source-side rule on real microarray to RNA-seq shifts."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from shared import np, pd, json, panels, top, save, unit, OUT
from cohorts import TASKS, read_cache
from develop import fast, inputs, fitted
from paircover.tail import combine, protected, load_model


def score(i):
    group, t, g, _ = TASKS[i]
    src = read_cache(t, "src")
    tgt = read_cache(t, "tgt")
    model = load_model()
    choice = json.loads((OUT / "choice.json").read_text())
    assert all(model[k] == choice[k] for k in choice)
    for name in model["experts"]:
        assert model["experts"][name] == fitted()["experts"][name]
    rows = []
    for d, names, q, x, keep, y, order in panels(src, tgt, 9906270 + i):
        s, z, f, prior = inputs(q, x, d == 0)
        for key in ["delete", "robust", "local_base"]:
            s[key] = fast(x, key, d == 0)
        local = s["local"]
        for view in ["base", "old", "no_bank", "no_source", "full", "delete", "robust"]:
            raw = combine(s[view], s["ridge"], choice["ridge_fraction"])
            v, r = protected(raw, local, z, f, choice["amount"])
            s["rank_" + view] = raw
            s["guard_" + view] = v
        s["rank"] = s.pop("rank_" + choice["model"])
        s["protected"] = s.pop("guard_" + choice["model"])
        constant = choice["constant"]
        s["static"] = constant * unit(s["rank"]) + (1 - constant) * unit(local)
        s["ridge_guard"], _ = protected(s["ridge"], local, z, f, choice["amount"])
        s["fixed_guard"], _ = protected(s["fixed"], local, z, f, choice["amount"])
        s["all_base"], _ = protected(
            s["rank_base"], s["local_base"], z, f, choice["amount"]
        )
        s["guard_ablated_local"], _ = protected(
            s["rank"], s["local_base"], z, f, choice["amount"]
        )
        # Same eligibility mask for all methods. No target values in scoring.
        eligible = np.flatnonzero(keep)
        rc1 = np.searchsorted(eligible, prior.select(keep))
        base = top(local[keep])
        for name, v in list(s.items()) + [("rc1", None)]:
            idx = rc1 if name == "rc1" else top(v[keep])
            hit = order[idx]
            rows.append(
                dict(
                    group=group,
                    project=t,
                    source=g,
                    draw=d,
                    method=name,
                    retention=r,
                    z=z,
                    concordance=f,
                    eligible=len(y),
                    hits=int((hit < len(y) // 20).sum()),
                    strict=int((hit < len(y) // 100).sum()),
                    changed=int(100 - np.isin(idx, base).sum()),
                    correlation=np.nan if v is None else unit(v[keep]) @ y,
                )
            )
    print("completed", group, t, flush=True)
    return rows


def contrasts(df):
    key = ["group", "project", "draw"]
    h = df.pivot(index=key, columns="method", values="hits")
    loss = h.rsub(h.local, axis=0).clip(lower=0)
    decline = h.lt(h.local, axis=0).astype(float)
    experiments = [
        ("retrieval", "protected", "ridge", h),
        ("unprotected_retrieval", "rank", "ridge", h),
        ("avoided_shortfall", "rank", "protected", loss),
        ("fewer_declines", "rank", "protected", decline),
        ("reliability", "protected", "guard_base", h),
        ("unprotected_features", "rank", "rank_base", h),
        ("all_reliability", "protected", "all_base", h),
        ("tail_objective_and_trees", "rank_base", "ridge", h),
        ("delete_added", "protected", "guard_robust", h),
        ("robust_added", "protected", "guard_delete", h),
        ("bank_added", "guard_full", "protected", h),
        ("local_added", "protected", "guard_ablated_local", h),
        ("gate_vs_static", "protected", "static", h),
        ("gate_vs_static_loss", "static", "protected", loss),
        ("cost_of_guard", "rank", "protected", h),
        ("vs_guarded_ridge", "protected", "ridge_guard", h),
        ("vs_rc1", "protected", "rc1", h),
    ]
    out = []
    for name, a, b, raw in experiments:
        for group in ("new", "replay"):
            t = (raw[a] - raw[b]).loc[group].groupby(level=0).mean()
            p = t.to_numpy()
            loo = (p.sum() - p) / (len(p) - 1)
            signs = np.array(list(product([-1, 1], repeat=len(p))))
            prob = (np.abs(signs @ p) >= abs(p.sum()) - 1.0e-10).mean()
            out.append(
                dict(
                    group=group,
                    contrast=name,
                    left=a,
                    right=b,
                    mean=p.mean(),
                    positive=(p > 1.0e-10).sum(),
                    negative=(p < -1.0e-10).sum(),
                    k=len(p),
                    minimum=p.min(),
                    maximum=p.max(),
                    loo_min=loo.min(),
                    loo_max=loo.max(),
                    signflip=prob,
                )
            )
    result = pd.DataFrame(out)
    primary = result[
        (result.group == "new")
        & result.contrast.isin(["retrieval", "avoided_shortfall", "reliability"])
    ].sort_values("signflip")
    result.loc[primary.index, "holm"] = np.minimum(
        1, np.maximum.accumulate(primary.signflip.to_numpy() * np.arange(3, 0, -1))
    )
    return result


def summarize(df):
    keys = ["group", "project", "draw"]
    wide = df.pivot(index=keys, columns="method", values="hits")
    for control in ("local", "source", "ridge"):
        df = df.merge(
            wide[control].rename("ref").reset_index(), on=keys, validate="many_to_one"
        )
        df[control + "_loss"] = (df.ref - df.hits).clip(lower=0)
        df[control + "_decline"] = (df.ref > df.hits).astype(float)
        df[control + "_delta"] = df.hits - df.ref
        df = df.drop(columns="ref")
    cols = [
        "hits",
        "strict",
        "correlation",
        "changed",
        "retention",
        "concordance",
        "z",
        "local_loss",
        "local_decline",
        "local_delta",
        "source_loss",
        "source_decline",
        "ridge_loss",
        "ridge_decline",
        "ridge_delta",
    ]
    projects = df.groupby(["group", "project", "method"])[cols].mean().reset_index()
    summary = projects.groupby(["group", "method"])[cols].mean().reset_index()
    return projects, summary


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(
            [r for rows in pool.map(score, range(len(TASKS))) for r in rows]
        )
    save(df, "draws")
    p, s = summarize(df)
    save(p, "projects")
    save(s, "summary")
    save(contrasts(df), "contrasts")
    reduced = p[(p.group == "new") & (p.project != "GBM")]
    save(
        reduced.groupby("method")[["hits", "strict", "local_loss", "local_decline"]]
        .mean()
        .reset_index(),
        "without_gbm",
    )
