"""Calibrate pair similarity on historical transfer tasks and project onto overlapping modules."""

from dataclasses import dataclass
import numpy as np
from . import Config, initialize, optimize, objective, shared
from .positive import signed

FEATURES = (
    "local_abs",
    "local_square",
    "local_signed",
    "local_context",
    "local_degree",
    "reference_abs",
    "reference_square",
    "reference_signed",
    "coherence",
    "shared_direction",
    "interaction",
    "reference_degree",
    "reference_context",
)


def normalized(v):
    a = v - v.mean()
    norm = np.linalg.norm(a)
    return a / norm if norm > 1e-12 else np.zeros_like(a)


def context(x):
    z = x @ x.T
    d = np.sqrt(np.maximum(np.diag(z), 1e-16))
    return z / np.outer(d, d)


def degree(a):
    d = a.mean(axis=1)
    return d[:, None] + d


def features(q):
    q = np.asarray(q, float)
    if (
        q.ndim != 3
        or len(q) < 3
        or q.shape[1] != q.shape[2]
        or not np.isfinite(q).all()
        or np.max(abs(q)) > 1 + 1e-8
    ):
        raise ValueError("Expected signed, aligned source and reference similarities")
    u = q[0]
    a = np.abs(u)
    r = q[1:]
    m = r.mean(0)
    ab = np.abs(r).mean(0)
    return (
        a,
        a * a,
        u,
        np.abs(context(u)),
        degree(a),
        ab,
        (r * r).mean(0),
        m,
        np.abs(m),
        u * m,
        a * ab,
        degree(ab),
        np.abs(context(m)),
    )


def design(q, ix=None):
    n = q.shape[1]
    ij = np.triu_indices(n, 1)
    if ix is not None:
        keep = np.asarray(ix, bool)
        if keep.shape != (n,):
            raise ValueError("Mapping mask has wrong length")
        ok = keep[ij[0]] & keep[ij[1]]
        ij = (ij[0][ok], ij[1][ok])
    return np.column_stack([normalized(a[ij]) for a in features(q)])


def statistics(q, ix, y):
    # Equal weight for each historical source-target task, irrespective of panel size.
    x = design(q, ix)
    if int(np.sum(ix)) != len(y):
        raise ValueError("Invalid historical target alignment")
    v = normalized(np.abs(np.corrcoef(y))[np.triu_indices(len(y), 1)])
    if not np.isfinite(v).all() or not v.any():
        raise ValueError("Invalid target")
    return x.T @ x, x.T @ v


def coefficients(tasks, penalty=0.1, cols=None):
    if len(tasks) < 2 or not penalty > 0:
        raise ValueError("Use multiple historical tasks and positive penalty")
    gram = np.mean([v[0] for v in tasks], 0)
    resp = np.mean([v[1] for v in tasks], 0)
    sel = np.arange(len(resp)) if cols is None else np.array(cols)
    b = np.zeros_like(resp)
    b[sel] = np.linalg.solve(
        gram[np.ix_(sel, sel)] + penalty * np.eye(len(sel)), resp[sel]
    )
    return b


def affinity(q, b):
    x = design(q)
    b = np.asarray(b, float)
    if b.shape != (len(FEATURES),) or not np.isfinite(b).all():
        raise ValueError("Invalid coefficient vector")
    n = q.shape[1]
    a = np.zeros((n, n))
    a[np.triu_indices(n, 1)] = x @ b
    return a + a.T


def source_seed(q, config=Config()):
    a = np.abs(q[0])
    seed, _ = initialize(a, config)
    z = shared(seed)
    if not z.any() or z.sum() == len(z) * (len(z) - 1):
        return np.zeros((len(z), 0), bool)
    return optimize(a**1.5, seed, config)[0]


def positive_scale(a):
    x = a[np.triu_indices(len(a), 1)]
    # Affine transformation solely for hierarchical initialization.
    z = np.maximum(a, 0) / max(1e-14, x.max())
    np.fill_diagonal(z, 0)
    return z


@dataclass
class Prediction:
    cover: np.ndarray
    seed: np.ndarray
    trace: tuple
    status: str
    start: str
    k: int


def project(a, seed, *, multiple=True, overlap=True):
    cfg = Config(max_memberships=2 if overlap else 1)
    trials = [("source", seed)]
    if multiple:
        scaled = positive_scale(a)
        for factor in (1.0, 1.4):
            init, _ = initialize(scaled, Config(cut_scale=factor))
            trials.append((str(factor), init))
    best = Prediction(
        np.zeros((len(a), 0), bool), seed, (), "no_informative_seed", "none", 0
    )
    for key, m in trials:
        if not overlap and (m.sum(1) > 1).any():
            continue
        if not np.isfinite(objective(a, m)):
            continue
        cover, trace, moves = optimize(a, m, cfg)
        if not best.trace or trace[-1] > best.trace[-1]:
            best = Prediction(
                cover,
                m,
                trace,
                "converged" if moves[-1] == 0 else "sweep_limit",
                key,
                cover.shape[1],
            )
    return best


def stack(source, references):
    parts = [source, *references]
    if len(parts) < 3 or len({len(x) for x in parts}) != 1:
        raise ValueError("Unaligned or missing studies")
    return np.stack([signed(x) for x in parts])


def discover(source, references, weights):
    q = stack(source, references)
    return project(affinity(q, weights), source_seed(q))


def projected_statistics(x, y, candidates):
    """Sufficient statistics within the span of feasible decision contrasts.
    Columns must be pair indicators, in the same order as the rows of x.
    """
    if len(x) != len(y):
        raise ValueError("Inconsistent target")
    zs = [normalized(np.asarray(z, float)) for z in candidates if np.max(z) != np.min(z)]
    if len(zs) < 2:
        return np.zeros((x.shape[1], x.shape[1])), np.zeros(x.shape[1]), 0
    d = np.column_stack([v - zs[0] for v in zs[1:]])
    l, v = np.linalg.eigh(d.T @ d)
    keep = l > max(l[-1] * 1e-10, 1e-12)
    h = (v[:, keep] / np.sqrt(l[keep])).T
    xx = h @ (d.T @ x)
    yy = h @ (d.T @ y)
    return xx.T @ xx, xx.T @ yy, int(keep.sum())


def task(q, ix, target, alternatives):
    x = design(q, ix)
    u = np.triu_indices(len(target), 1)
    y = normalized(np.abs(np.corrcoef(target))[u])
    if not y.any() or len(x) != len(y):
        raise ValueError("Invalid calibration task")
    c = [shared(m[ix])[u] for m in alternatives]
    p, r, k = projected_statistics(x, y, c)
    return np.column_stack([x.T @ x, x.T @ y]), np.column_stack([p, r]), k


def calibrate(moments, eta=4.0, penalty=0.1, cols=None):
    if eta < 0:
        raise ValueError("eta must be nonnegative")
    tasks = []
    for a, p in moments:
        G = a + eta * p
        tasks.append((G[:, :-1], G[:, -1]))
    return coefficients(tasks, penalty, cols)
