"""Alternative projections of the same expression-derived affinity and loss of secondary labels."""

import numpy as np
from core import optimize, Config


def first_pc(x, h):
    u = x - x.mean(1, keepdims=True)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.stack([np.linalg.svd(u[col], full_matrices=False)[2][0] for col in h.T], 1)
    return abs(u @ v)


def top_two(z, t):
    ids = np.argsort(-z, axis=1, kind="stable")[:, :2]
    mask = np.zeros_like(z, bool)
    ii = np.arange(len(z))[:, None]
    mask[ii, ids] = z[ii, ids] >= t
    return mask[:, mask.any(0)]


def nmf(a, k):
    best = None
    for seed in [401, 402, 403]:
        x = (
            np.random.default_rng(seed).uniform(0.1, 1, (len(a), k))
            * np.sqrt(a.mean() / k)
            * 2
        )
        for _ in range(300):
            x *= 0.5 + 0.5 * ((a @ x) / np.maximum(x @ (x.T @ x), 1e-14))
        loss = np.linalg.norm(a - x @ x.T)
        if best is None or loss < best[0]:
            best = loss, x.copy()
    return best[1]


def factorize(a, h):
    x = nmf(a, h.shape[1])
    ids = np.argsort(-x, axis=1, kind="stable")
    p, s = ids[:, 0], ids[:, 1]
    i = np.arange(len(x))
    strength = x[i, p]
    ratio = x[i, s] / np.maximum(strength, 1e-16)
    m = np.zeros_like(x, bool)
    m[i, p] = True
    results = {"NMF_one": m.copy()}
    for t in [0.5, 0.8]:
        z = m.copy()
        z[i, s] = ratio >= t
        results["NMF_" + str(t)] = z
    active = np.argsort(-strength, kind="stable")[: h.any(1).sum()]
    double = active[np.argsort(-ratio[active], kind="stable")[: (h.sum(1) > 1).sum()]]
    z = np.zeros_like(m)
    z[active, p[active]] = True
    z[double, s[double]] = True
    assert np.array_equal(np.sort(z.sum(1)), np.sort(h.sum(1)))
    results["NMF_budget"] = z
    return results


def leiden(a):
    import igraph as ig
    import leidenalg

    i, j = np.where(np.triu(a, 1) > 0)
    graph = ig.Graph(n=len(a), edges=list(zip(i, j)), directed=False)
    r = {}
    for res in [0.5, 1, 2]:
        p = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=a[i, j].tolist(),
            resolution_parameter=res,
            seed=941,
            n_iterations=-1,
        )
        r["Leiden_" + str(res)] = np.eye(len(p), dtype=bool)[p.membership]
    return r


def alternatives(m, x, a):
    h = m["Learn"]
    b = np.maximum(a, 0)
    r = {**leiden(b), **factorize(b, h)}
    eig = first_pc(x, m["signed"])
    for t in [0.5, 0.7]:
        r["kME_" + str(t)] = top_two(eig, t)
    for name, k in [("Continue", 1), ("Release", 2)]:
        r[name] = optimize(a, m["Hard"], Config(max_memberships=k))[0]
    return r


def primary(a, h):
    avg = (a @ h) / np.maximum(h.sum(0)[None, :] - 1, 1)
    p = np.where(h, avg, -np.inf).argmax(1)
    keep = np.zeros_like(h)
    i = np.where(h.any(1))[0]
    keep[i, p[i]] = True
    return keep


def rewire(h, keep, seed, B=199):
    # Swaps preserve the original row sums, module sizes, and every retained primary label.
    dual = np.where(h.sum(1) == 2)[0]
    if len(dual) < 2:
        raise ValueError("At least two dual rows needed")
    main = keep[dual].argmax(1)
    orig = (h & ~keep)[dual].argmax(1)
    second = orig.copy()
    rng = np.random.default_rng(seed)
    for b in range(B):
        n = len(dual) * (55 if b == 0 else 5)
        accepted = 0
        ij = rng.integers(len(dual), size=(n, 2))
        for i, j in ij:
            if second[i] != second[j] and main[i] != second[j] and main[j] != second[i]:
                second[i], second[j] = second[j], second[i]
                accepted += 1
        out = keep.copy()
        out[dual, second] = True
        assert np.array_equal(out.sum(1), h.sum(1)) and np.array_equal(
            out.sum(0), h.sum(0)
        )
        yield out, accepted / n, (second != orig).mean()
