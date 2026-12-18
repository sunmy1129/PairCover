"""A separate, experimental consensus estimator. Does not alter PairCover's frozen implementation."""

from paircover import Config, shared, objective, optimize
from paircover.predict import source_seed, affinity, project, stack, normalized
from paircover.positive import signed
from paircover.consensus import Consensus, solve
from scipy.special import ndtri
from scipy.stats import rankdata
import numpy as np


def correlation(x):
    if (np.ptp(x, axis=1) > 0).all():
        return signed(x)

    def unit(x):
        a = x - x.mean(1, keepdims=True)
        return np.divide(a, np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-15))

    u = unit(x)
    v = unit(ndtri((rankdata(x, axis=1) - 0.5) / x.shape[1]))
    q = (u @ u.T + v @ v.T) / 2
    np.fill_diagonal(q, 0)
    return q


def sample(x, rng):
    n = x.shape[1]
    idx = np.sort(rng.choice(n, max(8, int(0.8 * n)), replace=False))
    return correlation(x[:, idx])


def pairfit(q, b, mean=False):
    a = affinity(q, b)
    seed = source_seed(q)
    hard = source_seed(q, Config(max_memberships=1))
    h = project(a, seed)
    r = project(a, hard, overlap=False)
    masks = {"Learn": h.cover, "Hard": r.cover}
    if mean:
        masks["Mean"] = solve(
            np.minimum(abs(q), 1) ** 1.5, seed, Consensus(tail=1)
        ).cover
    return masks


def consensus_draws(fitted, masks, cap):
    n = len(fitted)
    ix = np.triu_indices(n, 1)
    valid = [h for h in masks if np.ptp(shared(h)[ix].astype(int))]
    if len(valid) < 8:
        raise ValueError("Fewer than eight informative draws")
    z = np.stack([normalized(shared(h)[ix].astype(float)) for h in valid])
    mu = z.mean(0)
    a = np.zeros((n, n))
    a[ix] = mu
    a = a + a.T
    medoid = valid[int(np.argmax(z @ mu))]
    sols = [("full", fitted), ("medoid", medoid)]
    if not np.linalg.norm(mu) > 1e-12:
        raise ValueError("Uninformative consensus")
    fits = []
    for name, m in sols:
        if not np.isfinite(objective(a, m)):
            continue
        h, trace, moves = optimize(a, m, Config(max_memberships=cap))
        fits.append((trace[-1], h, name, len(moves), not moves[-1]))
    score, h, name, sweeps, converged = max(fits, key=lambda x: x[0])
    return h, dict(
        valid=len(valid),
        start=name,
        consensus=score,
        mean_pair=float((np.linalg.norm(mu) ** 2 * len(valid) - 1) / (len(valid) - 1)),
        sweeps=sweeps,
        converged=converged,
    )


def ensemble(x, refs, b, seed, B=16):
    r = np.random.default_rng(seed)
    base = pairfit(stack(x, refs), b, mean=True)
    draws = [pairfit(np.stack([sample(u, r) for u in [x, *refs]]), b) for _ in range(B)]
    info = {}
    for k, new, cap in [("Learn", "Bag", 2), ("Hard", "BagHard", 1)]:
        base[new], info[new] = consensus_draws(base[k], [h[k] for h in draws], cap)
    return base, info
