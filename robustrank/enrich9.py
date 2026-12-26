"""Replay candidate identifiers for the 59 historical studies, no auxiliary archive labels."""

from common9 import *
from enrich import tasks, studies, SEED, hist, cohorts
from fit8 import augmented
from concurrent.futures import ProcessPoolExecutor


def one(job):
    label, t, p, seed, indices = job
    cohorts.PROCESSED = p
    s = cohorts.read_cache(t, "src")
    rng = np.random.default_rng(seed)
    rows = []
    for ids in indices:
        x = s.values[:, rng.permutation(s.shape[1])[:20]]
        pos = np.sort(np.argsort(-x.var(1), kind="stable")[:300])
        rows.append(
            ctx.archive_features(
                np.ascontiguousarray(x[pos]), panels(s.index[pos]), ids, normalized=True
            )
        )
    print(label, flush=True)
    return label, np.vstack(rows)


def run():
    d = augmented()
    batch = [(t, t, p, s) for t, p, s in tasks(False) + tasks(True)] + [
        ("B_" + t, t, hist.WORK, SEED + i) for i, (t, *_) in enumerate(studies())
    ]
    ix = d.groupby("project", sort=False)
    out = []
    for k in batch:
        view = ix.get_group(k[0])
        out.append(
            (
                *k,
                [
                    b.edge.to_numpy().astype(int)
                    for _, b in view.groupby("draw", sort=True)
                ],
            )
        )
    assert len(out) == 59
    with ProcessPoolExecutor(JOBS) as pool:
        result = dict(pool.map(one, out))
    a = np.empty((len(d), len(ctx.MARGINAL) + len(ctx.CONTEXT)), dtype="f4")
    for label, view in ix:
        a[view.index] = result[label]
    assert np.isfinite(a).all()
    if "--write" in sys.argv:
        np.savez_compressed(OUT / "archive.npz", features=a)
    np.testing.assert_allclose(
        a, np.load(OUT / "archive.npz")["features"], rtol=1e-5, atol=1e-6
    )
    print("Reference evidence checked", a.shape)


if __name__ == "__main__":
    run()
