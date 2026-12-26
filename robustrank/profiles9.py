"""Pairwise, post-lock profile identity checks on genes retained in the compact caches."""

from common9 import *
from external9 import cache
import hashlib


def hashes(x):
    return {
        hashlib.sha256(np.ascontiguousarray(row, dtype="<f8").tobytes()).digest()
        for row in x.T
    }


def profiles():
    data = []
    sites = pd.read_csv(BASE / "results/sites.csv")
    for r in sites.itertuples():
        for d, k in enumerate([r.first, r.second]):
            x, _ = cache(r.site, d)
            data.append((k, x))

    def pairs():
        for i, (k, x) in enumerate(data):
            for o, y in data[:i]:
                yield ("between_test", k, x, o, y)
        for r in archive_roster().itertuples():
            for key, n in [("a", r.first), ("b", r.second)]:
                with np.load(ARCHIVE / f"{r.project}_{key}.npz") as a:
                    y = pd.DataFrame(a["X"], index=a["genes"])
                for k, x in data:
                    yield ("archive", k, x, n, y)

    result = []
    for which, k, x, n, y in pairs():
        assert k != n
        genes = x.index.intersection(y.index)
        u = x.loc[genes].values
        v = y.loc[genes].values
        assert len(genes) > 50
        exact = len(hashes(u) & hashes(v))

        def unit(a):
            a = a - a.mean(0)
            return a / np.maximum(1e-15, np.linalg.norm(a, axis=0))

        r = unit(u).T @ unit(v)
        result.append(
            dict(
                group=which,
                study=k,
                other=n,
                genes=len(genes),
                pairs=r.size,
                exact=exact,
                near_identity=int((r >= 0.99999).sum()),
                maximum=r.max(),
            )
        )
    d = pd.DataFrame(result)
    path = OUT / "profiles.csv"
    if "--write" in sys.argv:
        d.to_csv(path, index=False, float_format="%.14g")
    pd.testing.assert_frame_equal(d, pd.read_csv(path), rtol=1e-9, atol=1e-9)
    print(
        d.groupby("group").agg(
            dict(
                genes="min",
                pairs="sum",
                exact="sum",
                near_identity="sum",
                maximum="max",
            )
        )
    )


if __name__ == "__main__":
    profiles()
