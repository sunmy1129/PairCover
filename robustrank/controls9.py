"""Descriptive, feature-count-matched negative controls. No external outcome tuning."""

from common9 import *
from paircover import context_rank as cr

SEEDS = (91201, 91202, 91203)


def shuffle(X, seed, index):
    # Separate incumbent and entrant bins. Keep all context measurements together.
    rng = np.random.default_rng([seed, index])
    y = X.copy()
    order = np.argsort(-X[:, 0], kind="stable")
    for group in (order[:100], order[100:]):
        ids = group[np.argsort(X[group, 46], kind="stable")]
        for chunk in np.array_split(ids, max(1, len(ids) // 10)):
            idx = rng.permutation(chunk)
            y[idx, 54:] = X[np.roll(idx, 1), 54:]
    return y


def train():
    from fit9 import dataset, export, HGB

    d = dataset()
    w = len(d) / (
        d.project.nunique() * d.groupby("project").project.transform("size").to_numpy()
    )
    raw = d[DIMS].values
    groups = list(d.groupby("group", sort=False).indices.values())
    assert all(len(v) >= 200 for v in groups)
    y = d.label.to_numpy().astype(int)
    results = {}
    for seed in SEEDS:
        x = np.empty_like(raw)
        mu = np.empty_like(raw)
        for i, ix in enumerate(groups):
            x[ix] = shuffle(raw[ix], seed, i)
            mu[ix] = x[ix].T.mean(1)
        heads = {}
        for name, z in [("absolute", x), ("relative", np.column_stack((x - mu, mu)))]:
            est = HGB(
                max_iter=55,
                learning_rate=0.09,
                max_leaf_nodes=9,
                l2_regularization=12,
                early_stopping=False,
                min_samples_leaf=100,
                random_state=4,
            )
            est.fit(z, y, sample_weight=w)
            heads[name] = export(est)
            np.testing.assert_allclose(
                m.evaluate(z[:1000], heads[name]),
                est.predict_proba(z[:1000])[:, 1],
                rtol=0,
                atol=2e-14,
            )
        results[str(seed)] = heads
        print("Fitted control", seed, flush=True)
    path = BASE / "placebos.json"
    if "--write" in sys.argv:
        path.write_text(
            json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n"
        )
    assert results == json.loads(path.read_text())


def evaluate():
    from replay9 import batches

    fit = json.loads((BASE / "placebos.json").read_text())
    rows = []
    for j, (info, pool, X, c, chosen, rank, _, _) in enumerate(batches()):
        y = rank <= info["eligible"] // 20
        p = cr.predict(X, "full")
        q = cr.predict(X, "mean")
        decide = lambda a: cr.decide(X[:, 0], c, a, q)
        z = decide(p)
        assert set(pool[z["idx"]]) == set(chosen)
        for s in SEEDS:
            f = fit[str(s)]
            a = np.asfortranarray(shuffle(X, s, 100000 + j))
            mu = np.broadcast_to(a.mean(0), a.shape)
            b = (
                m.evaluate(a, f["absolute"])
                + m.evaluate(np.column_stack((a - mu, mu)), f["relative"])
            ) / 2
            shadow = decide(b)
            np.testing.assert_array_equal(shadow["admitted"], z["admitted"])
            h = int(y[z["idx"]].sum())
            h2 = int(y[shadow["idx"]].sum())
            rows.append(
                dict(
                    block=info["block"],
                    seed=s,
                    split=h,
                    shuffled=h2,
                    delta=h - h2,
                    displaced=len(set(z["retained"]) - set(shadow["retained"])),
                )
            )
    tab = pd.DataFrame(rows).groupby(["block", "seed"], as_index=False).mean()
    t = tab.drop(columns="block").groupby("seed", as_index=False).mean()
    for name, data in [("control_blocks", tab), ("control_means", t)]:
        path = OUT / (name + ".csv")
        if "--write" in sys.argv:
            data.to_csv(path, index=False, float_format="%.14g")
        pd.testing.assert_frame_equal(data, pd.read_csv(path), rtol=1e-10, atol=1e-10)
    print(t.to_string(index=False))


if __name__ == "__main__":
    if "--fit" in sys.argv:
        train()
    else:
        evaluate()
