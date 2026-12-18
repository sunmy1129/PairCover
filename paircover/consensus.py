"""Study-balanced overlapping gene modules with a lower-tail objective."""

from dataclasses import dataclass
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
from . import Config, initialize, shared, _unit, optimize


@dataclass(frozen=True)
class Consensus:
    reference_weight: float = 0.50
    tail: float = 0.5
    power: float = 1.5
    min_size: int = 5
    cut_scale: float = 1.4
    memberships: int = 2
    sweeps: int = 20
    anchored: bool = True

    def __post_init__(self):
        if not 0 <= self.reference_weight <= 1 or not 0 < self.tail <= 1:
            raise ValueError("Require a weight in [0,1] and a tail fraction in (0,1]")
        self.settings()

    def settings(self):
        return Config(
            min_size=self.min_size,
            cut_scale=self.cut_scale,
            power=self.power,
            max_memberships=self.memberships,
            max_sweeps=self.sweeps,
        )


@dataclass
class Result:
    cover: np.ndarray
    seed: np.ndarray
    trace: tuple
    moves: tuple
    correlations: np.ndarray
    tail_count: int
    status: str


def similarity(x):
    """Mix sample Pearson and within-gene normal score correlations before taking magnitudes."""
    a = np.asarray(x, float)
    if a.ndim != 2 or min(a.shape) < 8 or not np.isfinite(a).all():
        raise ValueError("Use a finite panel of at least 8 genes and 8 samples")
    u = _unit(a)
    v = _unit(ndtri((rankdata(a, axis=1) - 0.5) / a.shape[1]))
    q = np.minimum(1.0, np.abs(u @ u.T + v @ v.T) * 0.5)
    np.fill_diagonal(q, 0.0)
    return q


def layers(source, references):
    """All expression matrices must be in the same gene order. Samples may differ."""
    ref = list(references)
    if len(ref) < 2:
        raise ValueError("Provide at least two separate reference cohorts")
    if any(len(x) != len(source) for x in ref):
        raise ValueError("Unaligned panel lengths")
    return np.stack([similarity(x) for x in [source, *ref]])


def normalize(q):
    v = np.array(q, dtype=float, copy=True)
    if (
        v.ndim != 3
        or v.shape[0] < 3
        or v.shape[1] != v.shape[2]
        or not np.isfinite(v).all()
        or not np.allclose(v, v.swapaxes(1, 2))
    ):
        raise ValueError("Expected a stack of finite symmetric matrices")
    ix = np.triu_indices(v.shape[1], 1)
    for r in v:
        r -= r[ix].mean()
        np.fill_diagonal(r, 0.0)
        norm = np.linalg.norm(r[ix])
        if norm <= 1e-12:
            raise ValueError("An input layer has no measurable pair variation")
        r /= norm
    return v


def lower_score(values, weight, h):
    """First axis enumerates source then references. Re-rank separately for every move."""
    if h == len(values) - 1:
        tail = values[1:]
    else:
        tail = np.partition(values[1:], h - 1, axis=0)[:h]
    return (1 - weight) * values[0] + weight * tail.mean(axis=0)


def correlations(z, standard):
    ix = np.triu_indices(len(z), 1)
    keep = z[ix]
    m = int(keep.sum())
    if not 0 < m < len(keep):
        raise ValueError("A nonconstant co-membership vector is required")
    return standard[:, ix[0][keep], ix[1][keep]].sum(1) / np.sqrt(
        m * (1 - m / len(keep))
    )


def solve(q, initial, cfg=Consensus()):
    """Optimize the exact source and worst-h reference correlations on a fixed panel.
    Input q contains the final nonnegative or signed pair weights, prior to centering.
    """
    a = normalize(q)
    D, n, _ = a.shape
    m = np.asarray(initial)
    if (
        m.ndim != 2
        or m.shape[0] != n
        or not np.isin(m, [0, 1]).all()
        or (m.sum(1) > cfg.memberships).any()
        or (m.sum(0) < cfg.min_size).any()
    ):
        raise ValueError("Infeasible starting cover")
    seed = m.astype(bool, copy=True)
    m = seed.copy()
    k = m.shape[1]
    N = n * (n - 1) // 2
    z = shared(m)
    h = int(np.ceil((D - 1) * cfg.tail))
    corr = correlations(z, a)
    count = int(z.sum() // 2)
    mass = corr * np.sqrt(count * (1 - count / N))
    baseline = corr.copy() if cfg.anchored else np.zeros(D)
    score = float(lower_score(corr - baseline, cfg.reference_weight, h))
    trace = [score]
    moves = []
    # Column k and bin B are empty sentinels.
    l, r = (
        np.triu_indices(k, 1)
        if cfg.memberships == 2
        else (np.array([], int), np.array([], int))
    )
    first = np.r_[k, np.arange(k), l]
    second = np.r_[k, np.full(k, k), r]
    B = len(l)
    lookup = np.full((k + 1, k + 1), B, dtype=int)
    lookup[l, r] = np.arange(B)
    slots = np.full((2, n), k, dtype=int)
    i, j = np.nonzero(m)
    offset = m.sum(1).cumsum() - m.sum(1)
    slots[np.arange(len(i)) - offset[i], i] = j
    pair = lookup[slots[0], slots[1]]
    size = np.r_[m.sum(0), 0]
    both = np.bincount(pair, minlength=B + 1)
    offsets = np.arange(D)[:, None]

    def bins(ids, weights, width):
        return np.bincount(
            (ids + offsets * width).ravel(), weights.ravel(), minlength=D * width
        ).reshape(D, width)

    for _ in range(cfg.sweeps):
        changed = 0
        for i in range(n):
            row = a[:, i, :]
            base = mass - row[:, z[i]].sum(1)
            ne = count - int(z[i].sum())
            old = slots[:, i].copy()
            size[old[old < k]] -= 1
            both[pair[i]] -= 1
            widths = size[first] + size[second]
            totals = bins(slots[0], row, k + 1) + bins(slots[1], row, k + 1)
            totals[:, k] = 0
            add = totals[:, first] + totals[:, second]
            if B:
                widths[-B:] -= both[:B]
                add[:, -B:] -= bins(pair, row, B + 1)[:, :B]
            edges = ne + widths
            valid = (edges > 0) & (edges < N)
            for c in old:
                if c < k and size[c] < cfg.min_size:
                    valid &= (first == c) | (second == c)
            values = (base[:, None] + add) / np.sqrt(
                np.maximum(edges * (1 - edges / N), 1e-12)
            ) - baseline[:, None]
            tail = lower_score(values, 1.0, h)
            scores = (1 - cfg.reference_weight) * values[
                0
            ] + cfg.reference_weight * tail
            if cfg.anchored:
                valid &= tail >= -1.0e-12

            scores[~valid] = -np.inf
            win = int(scores.argmax())
            if scores[win] > score + 1e-12:
                count = int(edges[win])
                mass = base + add[:, win]
                score = float(scores[win])
                slots[:, i] = first[win], second[win]
                pair[i] = lookup[first[win], second[win]]
                m[i] = False
                pick = slots[:, i]
                m[i, pick[pick < k]] = True
                mask = m[:, m[i]].any(1)
                mask[i] = False
                z[:, i] = z[i, :] = mask
                changed += 1
            current = slots[:, i]
            size[current[current < k]] += 1
            both[pair[i]] += 1
        trace.append(score)
        moves.append(changed)
        if not changed:
            break
    corr = correlations(shared(m), a)
    if abs(float(lower_score(corr - baseline, cfg.reference_weight, h)) - score) > 1e-9:
        raise ArithmeticError("Mismatch in cached objective")
    status = "converged" if moves and moves[-1] == 0 else "sweep_limit"
    return Result(m, seed, tuple(trace), tuple(moves), corr, h, status)


def fit(q, cfg=Consensus(), *, initial=None):
    q = np.asarray(q, float)
    if (
        q.ndim != 3
        or q.shape[1] != q.shape[2]
        or q.shape[0] < 3
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1 + 1e-8
    ):
        raise ValueError("Use aligned similarity matrices in [0,1]")
    warm = initial is None and cfg.anchored
    if initial is None:
        weight = 0.0 if cfg.anchored else cfg.reference_weight
        init = (1 - weight) * q[0] + weight * q[1:].mean(axis=0)
        initial, _ = initialize(init, cfg.settings())
    z = shared(initial)
    if not z.any() or z.all() or z.sum() == len(z) * (len(z) - 1):
        empty = np.zeros((len(q[0]), 0), bool)
        return Result(
            empty,
            empty,
            (),
            (),
            np.full(len(q), np.nan),
            int(np.ceil((len(q) - 1) * cfg.tail)),
            "no_informative_seed",
        )
    if warm:
        initial = optimize(q[0] ** cfg.power, initial, cfg.settings())[0]
    return solve(q**cfg.power, initial, cfg)


def discover(source, references, cfg=Consensus()):
    """Use only gene-aligned training profiles. Never add the evaluation cohort."""
    return transfer(source, layers(source, references), cfg)


def core(q, cfg=Consensus()):
    """Tissue-neutral modules. Each real layer has equal status, including the source."""
    a = np.asarray(q, float)
    if a.ndim != 3 or len(a) < 3 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Use a source and at least two references")
    center = (a**cfg.power).mean(axis=0) ** (1.0 / cfg.power)
    return fit(np.concatenate([center[None, :, :], a]), cfg)


def transfer(source, q, cfg=Consensus()):
    """Apply the original source noise screen to aligned similarity layers."""
    u = _unit(np.asarray(source, float))
    p, n = u.shape
    if q.shape[1:] != (p, p):
        raise ValueError("Source dimensions disagree")
    if (
        np.linalg.eigvalsh(u @ u.T if p <= n else u.T @ u)[-1]
        <= 1.05 * (1 + np.sqrt(p / (n - 1))) ** 2
    ):
        empty = np.zeros((p, 0), bool)
        return Result(
            empty,
            empty,
            (),
            (),
            np.full(len(q), np.nan),
            int(np.ceil((len(q) - 1) * cfg.tail)),
            "no_spike",
        )
    return fit(q, cfg)
