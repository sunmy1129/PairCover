"""Offline numerical audit and optional independent source/target replay from prepared arrays."""

import sys
from itertools import combinations
from locked import verify_lock, OUT, WORK, PROJECTS, np, pd, refs
from inference import compute


def audit():
    verify_lock()
    v = pd.read_csv(OUT / "draws.csv")
    r = pd.read_csv(OUT / "rotations.csv")
    info = pd.read_csv(OUT / "cohorts.csv")
    assert info.project.to_list() == [row[0] for row in PROJECTS]
    assert info.source_n.to_list() == [row[3] for row in PROJECTS]
    assert (info.target_n >= 20).all()
    assert (
        (info[["overlap_gsm", "duplicate_profiles", "overlap_barcodes"]] == 0)
        .all()
        .all()
    )
    for k, out in compute(v, r).items():
        ref = pd.read_csv(OUT / (k + ".csv"))
        pd.testing.assert_frame_equal(
            out.rename_axis(None, axis=1),
            ref,
            check_dtype=False,
            atol=1e-10,
            rtol=1e-10,
        )
    wide = v[v.draw < 20].pivot(
        index=["project", "draw"], columns="method", values="hits"
    )
    result = pd.read_csv(OUT / "contrasts.csv").set_index("contrast")
    p = []
    for key, other in [("increment", "ridge"), ("weight", "constant")]:
        x = (wide.adaptive - wide[other]).groupby(level=0).sum().to_numpy(int)
        assert x.shape == (10,)
        count = 0
        for n in range(11):
            for subset in combinations(x, n):
                count += int(abs(sum(x) - 2 * sum(subset)) >= abs(sum(x)))
        assert count == result.loc[key, "extreme"]
        assert count / 1024 == result.loc[key, "signflip"]
        np.testing.assert_allclose(
            x.mean() / 20, result.loc[key, "delta"], atol=1.0e-11
        )
        p.append(count / 1024)
    values = [min(1.0, max(2 * min(p), a)) for a in p]
    np.testing.assert_allclose(values, result.loc[["increment", "weight"], "holm"])
    print("Confirmed exact sign counts and Holm adjustment for two contrasts.")
    print(
        "Verified",
        len(v),
        "method-draw rows,",
        len(r),
        "rotation rows and all derived exports.",
    )


def raw_replay(row):
    """Independent rolling panel creation and public predictions on two draws per project."""
    import cohorts
    from paircover.tail import rank
    from paircover.stability import adaptive
    from paircover.transfer import unit

    i, t = row
    cohorts.PROCESSED = WORK / "ready"
    src = cohorts.read_cache(t, "src")
    tgt = cohorts.read_cache(t, "tgt")
    rng = np.random.default_rng(9906288 + i)
    tmp = pd.read_csv(OUT / "draws.csv")
    data = tmp[tmp.project == t].set_index(["draw", "method"])
    for d in range(100):
        cols = rng.permutation(src.shape[1])[:20]
        if d not in (0, 99):
            continue
        view = src.iloc[:, cols]
        genes = view.var(axis=1).nlargest(300).index.sort_values()
        a = view.loc[genes].values
        bank = [v.loc[genes].values for v in refs()]
        vectors, diag = rank(a, bank)
        vectors["adaptive"], w = adaptive(a, bank, vectors)
        np.testing.assert_allclose(
            data.loc[(d, "adaptive"), "stability"], w, atol=1e-11
        )
        np.testing.assert_allclose(
            data.loc[(d, "adaptive"), "retention"], diag["retention"], atol=1e-11
        )
        hits = genes.isin(tgt.index)
        ind = np.triu_indices(300, 1)
        mask = hits[ind[0]] & hits[ind[1]]
        y = np.abs(np.corrcoef(tgt.loc[genes[hits]].values))[
            np.triu_indices(hits.sum(), 1)
        ]
        targets = np.argsort(-y, kind="stable")
        for name, s in vectors.items():
            pred = np.argsort(-s[mask], kind="stable")[:100]
            x = data.loc[(d, name)]
            for num, k in [(20, "hits"), (100, "strict")]:
                assert len(set(pred) & set(targets[: len(y) // num])) == x[k]
            np.testing.assert_allclose(
                x.correlation, unit(y) @ unit(s[mask]), atol=1e-10
            )
    print("Passed", t, flush=True)


if __name__ == "__main__":
    audit()
    if "--raw" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(3) as pool:
            list(pool.map(raw_replay, [(i, r[0]) for i, r in enumerate(PROJECTS)]))
