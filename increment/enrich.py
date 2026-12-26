"""Align added measurements to historical designs by replaying the original source sampling."""

from common8 import *
from input_pairs import studies, refs, cohorts, prev
from extract_edges import tasks
from validate import SEED
from paircover import risk
from concurrent.futures import ProcessPoolExecutor


def one(job):
    label, t, p, seed = job
    file = WORK / (label + ".npz")
    if file.exists():
        return
    cohorts.PROCESSED = p
    src, tgt = [cohorts.read_cache(t, s) for s in ("src", "tgt")]
    bank = [q.loc[src.index].values for q in refs()]
    rng = np.random.default_rng(seed)
    blocks = []
    for j in range(20):
        s = src.values[:, rng.permutation(src.shape[1])[:20]]
        pos = np.sort(np.argsort(-s.var(1), kind="stable")[:300])
        x = np.ascontiguousarray(s[pos])
        b = [np.ascontiguousarray(r[pos]) for r in bank]
        genes = src.index[pos]
        ok = genes.isin(tgt.index)
        mask = ok[ep.I] & ok[ep.J]
        a = risk.scores(x, b, risk.load()["fixed_weight"], evaluator=prev.fast)[0]
        valid = np.flatnonzero(mask)
        pool = np.unique(
            np.concatenate(
                [valid[np.argsort(-a[k][valid], kind="stable")[:200]] for k in m.BASE]
            )
        )
        v = risk.unit(a["ridge"]) * np.sqrt(len(ep.I))
        blocks.append(np.column_stack((v[pool], pool, ep.features(x, b, pool))))
    np.savez(file, x=np.vstack(blocks))
    print(label, len(np.vstack(blocks)), flush=True)


def assemble():
    d = base()
    rows = []
    for label, z in d.groupby("project", sort=False):
        with np.load(WORK / (label + ".npz")) as u:
            t = u["x"]
        np.testing.assert_allclose(t[:, 0], z.ridge, rtol=0, atol=2e-10, err_msg=label)
        rows.append(t[:, 1:])
    a = np.vstack(rows)
    np.savez_compressed(
        OUT / "historical.npz",
        features=a[:, 1:].astype("f4"),
        pool=a[:, 0].astype("u2"),
        columns=np.array(ep.COLUMNS),
    )
    print("Verified", len(a), "candidates")


if __name__ == "__main__":
    batch = [(t, t, p, s) for t, p, s in tasks(False) + tasks(True)] + [
        ("B_" + t, t, hist.WORK, SEED + i) for i, (t, *_) in enumerate(studies())
    ]
    with ProcessPoolExecutor(int(os.getenv("INC_JOBS", "6"))) as pool:
        list(pool.map(one, batch))
    assemble()
