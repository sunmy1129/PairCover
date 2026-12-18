"""PairCover. Estimate an overlapping module cover from a single expression panel."""

from dataclasses import dataclass
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import ndtri
from scipy.stats import rankdata


@dataclass(frozen=True)
class Config:
    power: float = 1.5
    cut_scale: float = 1.4
    rank_weight: float = 0.5
    min_size: int = 5
    max_memberships: int = 2
    max_sweeps: int = 20
    spectral: bool = True

    def __post_init__(self):
        if not (
            0.25 <= self.power <= 8
            and 0.1 <= self.cut_scale <= 3
            and 0 <= self.rank_weight <= 1
        ):
            raise ValueError("Invalid power, cut multiplier or rank weight")
        for v in (self.min_size, self.max_memberships, self.max_sweeps):
            if type(v) is not int:
                raise ValueError("Expected integer size and iteration limits")
        if (
            self.min_size < 3
            or self.max_memberships not in (1, 2)
            or self.max_sweeps < 0
        ):
            raise ValueError("Invalid size, membership or iteration limits")


@dataclass
class Fit:
    cover: np.ndarray
    initial: np.ndarray
    trace: tuple
    moves: tuple
    status: str
    cutoff: float | None
    spike: float
    converged: bool
    rank: int
    weight: float


def _unit(x):
    xc = x - x.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(xc, axis=1, keepdims=True)
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Remove constant or numerically degenerate genes")
    return xc / scale


def affinity(x, rank_weight=0.5):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 8 or not np.isfinite(x).all():
        raise ValueError("Use a finite matrix with at least 8 genes and 8 samples")
    if not 0 <= rank_weight <= 1:
        raise ValueError("Invalid rank weight")
    p, n = x.shape
    u = _unit(x)
    corr = u @ u.T
    edge = (1 + np.sqrt(p / (n - 1))) ** 2
    val, vec = np.linalg.eigh(corr if p <= n else u.T @ u)
    spike = float(val[-1] / edge)
    if rank_weight:
        v = _unit(ndtri((rankdata(x, axis=1) - 0.5) / n))
        corr = (1 - rank_weight) * corr + rank_weight * (v @ v.T)
    q = np.minimum(np.abs(corr), 1.0)
    np.fill_diagonal(q, 0.0)
    if spike <= 1.05:
        return q, q, spike, 0, 0.0
    # Re-estimate the residual noise floor after removing separated factors.
    k = 1
    for _ in range(5):
        noise = max(0.0, (p - val[-k:].sum()) / (p - k))
        new = min(
            min(p, n - 1) // 3,
            int(np.count_nonzero(val > max(1e-10 * val[-1], edge * noise))),
        )
        if new <= k:
            break
        k = new
    if k < 2:
        return q, q, spike, k, 0.0
    noise = max(0.0, (p - val[-k:].sum()) / (p - k))
    w = val[-k:]
    vectors = vec[:, -k:] if p <= n else (u @ vec[:, -k:]) / np.sqrt(w)
    load = vectors * np.sqrt(np.maximum(w - noise, 0.0))
    # A length floor limits amplification of tiny, poorly determined projections.
    b = load / np.maximum(np.linalg.norm(load, axis=1, keepdims=True), 0.32)
    direction = np.clip(np.abs(b @ b.T), 0, 1)
    np.fill_diagonal(direction, 0)
    gap = max(0.0, 1.0 - val[-k - 1] / w[0])
    weight = float(gap / (gap + 1 / np.sqrt(n - 1)))
    return q, direction, spike, k, weight


def initialize(q, cfg):
    """Use the unrestricted one-dimensional binary split as a scale for average linkage."""
    n = len(q)
    v = q[np.triu_indices(n, 1)]
    desc = np.sort(v)[::-1]
    k = np.arange(1, len(v))
    split = int(
        np.argmax(np.cumsum(desc - desc.mean())[:-1] / np.sqrt(k * (1 - k / len(v))))
    )
    raw = float((desc[split] + desc[split + 1]) / 2)
    cut = float(min(1.0, cfg.cut_scale * raw))
    tree = linkage(np.maximum(0, 1 - v), method="average")
    labels = fcluster(tree, 1 - cut, criterion="distance")
    m = labels[:, None] == np.unique(labels)
    if not (m.sum(axis=0) >= cfg.min_size).any() and cut > raw:
        cut = raw
        labels = fcluster(tree, 1 - cut, criterion="distance")
        m = labels[:, None] == np.unique(labels)
    return m[:, m.sum(axis=0) >= cfg.min_size], cut


def shared(m):
    h = np.asarray(m)
    if h.ndim != 2 or not np.isin(h, [0, 1]).all():
        raise ValueError("Expected binary memberships")
    h = h.astype(bool, copy=False)
    z = h @ h.T
    np.fill_diagonal(z, False)
    return z


def objective(q, m):
    """Pearson correlation on the strict upper triangle, NaN if either vector is constant."""
    q = np.asarray(q, float)
    if q.shape != (len(m), len(m)):
        raise ValueError("Check pair dimensions")
    i = np.triu_indices(len(m), 1)
    z = shared(m)[i]
    if z.all() or not z.any():
        return np.nan
    a = q[i] - q[i].mean()
    if np.linalg.norm(a) <= 1e-13:
        return np.nan
    return float(a[z].sum() / (np.linalg.norm(a) * np.sqrt(z.sum() * (1 - z.mean()))))


def optimize(q, initial, cfg=Config()):
    """Exact row best responses. Each membership row is empty, a singleton or a pair.

    At a row update, subtract its incident edges. A candidate union is scored from
    module totals minus the intersection, so shared pairs are counted only once.
    """
    q = np.asarray(q, float)
    m = np.asarray(initial)
    if (
        m.ndim != 2
        or q.shape != (len(m), len(m))
        or not np.allclose(q, q.T)
        or not np.isfinite(q).all()
    ):
        raise ValueError("Check symmetric score matrix and aligned membership")
    if (
        not np.isin(m, [0, 1]).all()
        or (m.sum(1) > cfg.max_memberships).any()
        or (m.sum(0) < cfg.min_size).any()
    ):
        raise ValueError("Infeasible initial membership")
    m = m.astype(bool, copy=True)
    n, k = m.shape
    z = shared(m)
    ix = np.triu_indices(n, 1)
    mean = q[ix].mean()
    a = q - mean
    np.fill_diagonal(a, 0)
    norm = np.linalg.norm(a[ix])
    e = int(z[ix].sum())
    total = n * (n - 1) // 2
    if norm < 1e-13 or e == 0 or e == total:
        raise ValueError("Undefined initial objective")
    a /= norm
    mass = a[ix][z[ix]].sum()
    score = mass / np.sqrt(e * (1 - e / total))
    trace = [float(score)]
    moves = []
    # Each possible pair of real columns has a bin. k stands for an empty slot.
    left, right = (
        np.triu_indices(k, 1)
        if cfg.max_memberships == 2
        else (np.empty(0, int), np.empty(0, int))
    )
    first = np.r_[k, np.arange(k), left]
    second = np.r_[k, np.full(k, k), right]
    bins = len(left)
    lookup = np.full((k + 1, k + 1), bins, dtype=int)
    lookup[left, right] = np.arange(bins)
    slots = np.full((2, n), k, dtype=int)
    rows, cols = np.nonzero(m)
    off = np.cumsum(m.sum(1)) - m.sum(1)
    slots[np.arange(len(rows)) - off[rows], rows] = cols
    labels = lookup[slots[0], slots[1]]
    count = np.r_[m.sum(0), 0]
    overlaps = np.bincount(labels, minlength=bins + 1)
    for _ in range(cfg.max_sweeps):
        changed = 0
        for i in range(n):
            # Statistics without row i. Empty slots contribute zero.
            prev = z[i]
            base_n = e - int(prev.sum())
            base_s = mass - a[i, prev].sum()
            old = slots[:, i].copy()
            count[old] -= 1
            count[k] = 0
            overlaps[labels[i]] -= 1
            sizes = count[first] + count[second]
            gains = np.bincount(slots[0], weights=a[i], minlength=k + 1) + np.bincount(
                slots[1], weights=a[i], minlength=k + 1
            )
            gains[k] = 0
            sums = gains[first] + gains[second]
            if bins:
                sizes[-bins:] -= overlaps[:bins]
                sums[-bins:] -= np.bincount(labels, weights=a[i], minlength=bins + 1)[
                    :bins
                ]
            edges = base_n + sizes
            good = (edges > 0) & (edges < total)
            for col in old:
                if col < k and count[col] < cfg.min_size:
                    good &= (first == col) | (second == col)
            values = (base_s + sums) / np.sqrt(
                np.maximum(edges * (1 - edges / total), 1e-12)
            )
            values[~good] = -np.inf
            win = int(np.argmax(values))
            if values[win] > score + 1.0e-12:
                e = int(edges[win])
                mass = base_s + sums[win]
                score = float(values[win])
                slots[:, i] = first[win], second[win]
                labels[i] = lookup[first[win], second[win]]
                m[i] = False
                if first[win] < k:
                    m[i, first[win]] = True
                if second[win] < k:
                    m[i, second[win]] = True
                mask = m[:, m[i]].any(1)
                mask[i] = False
                z[:, i] = z[i, :] = mask
                changed += 1
            count[slots[:, i]] += 1
            count[k] = 0
            overlaps[labels[i]] += 1
        trace.append(float(score))
        moves.append(changed)
        if changed == 0:
            break
    if abs(objective(q, m) - trace[-1]) > 1e-9:
        raise RuntimeError("Inconsistent objective")
    return m, tuple(trace), tuple(moves)


def discover(x, cfg=Config(), *, initial=None):
    """Fit on source genes x samples only. Optional initial columns can replace the tree."""
    q, direction, spike, rank, weight = affinity(x, cfg.rank_weight)
    if not cfg.spectral:
        weight = 0.0
    n = len(q)
    empty = np.zeros((n, 0), bool)
    cut = None

    def stop(status):
        return Fit(empty, empty, (), (), status, cut, spike, False, rank, weight)

    if spike <= 1.05:
        return stop("no_spike")
    if np.ptp(q[np.triu_indices(n, 1)]) < 1e-12:
        return stop("constant_affinity")
    if initial is None:
        m, cut = initialize(q, cfg)
    else:
        m = np.asarray(initial)
        if m.ndim != 2 or m.shape[0] != n:
            raise ValueError("Unaligned initialization")
    if not m.shape[1]:
        return stop("no_core")
    if m.shape[1] == 1 and m.all():
        return stop("single_block")
    h, trace, moves = optimize(
        ((1 - weight) * q + weight * direction) ** cfg.power, m, cfg
    )
    return Fit(
        h,
        m.astype(bool),
        trace,
        moves,
        "ok",
        cut,
        spike,
        bool(moves and not moves[-1]),
        rank,
        weight,
    )
