"""Reliability-aware ranking. All deployment inputs are source or reference data."""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from . import _unit
from .predict import FEATURES, design, stack
from .transfer import center_columns, unit

NAMES = FEATURES + (
    "jackknife",
    "local_x_jackknife",
    "dispersion",
    "sign_agreement",
    "signed_gap",
    "reference_x_jackknife",
    "shared_x_dispersion",
    "shared_x_jackknife",
)
LOCAL = (0, 1, 2, 3, 4, 13, 14)
EXPERTS = {
    "local": LOCAL,
    "plain": tuple(range(13)),
    "transfer": tuple(range(len(NAMES))),
}
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def jackknife(source):
    """Pearson delete-one standard error. Maximal uncertainty if a deletion is singular."""
    x = _unit(np.asarray(source, float))
    p, n = x.shape
    if n < 4:
        raise ValueError("At least four observations needed")
    i, j = np.triu_indices(p, 1)
    r = (x @ x.T)[i, j]
    mean = np.zeros_like(r)
    ss = np.zeros_like(r)
    singular = np.zeros(p, bool)
    c = n / (n - 1)
    for k, v in enumerate(x.T, 1):
        a = 1 - c * v * v
        singular |= a <= 1e-12
        scale = np.sqrt(np.maximum(a, 1e-12))
        deletion = (r - c * v[i] * v[j]) / (scale[i] * scale[j])
        delta = deletion - mean
        mean += delta / k
        ss += delta * (deletion - mean)
    se = np.sqrt(np.maximum(ss, 0) / c)
    se[singular[i] | singular[j]] = np.sqrt(n - 1)
    return se


def alignment(x, y):
    """Standardize signed edge agreement under uniform permutation of *genes*.

    For centered edges v, sum over ordered pairs in each orbit (same edge,
    shared vertex, disjoint edges). This counts dependent edges exactly.
    """
    if x.shape != y.shape or x.ndim != 2 or len(x) != x.shape[1] or len(x) < 4:
        raise ValueError("Expected two aligned square matrices of order >=4")
    p = len(x)
    i, j = np.triu_indices(p, 1)
    m = len(i)

    def parts(matrix):
        v = matrix[i, j].copy()
        v = v - v.mean()
        d = np.bincount(i, weights=v, minlength=p) + np.bincount(
            j, weights=v, minlength=p
        )
        same = v @ v
        adjacent = d @ d - 2 * same
        return v, np.array([same, adjacent, -same - adjacent])

    a, u = parts(x)
    b, v = parts(y)
    counts = m * np.array([1, 2 * (p - 2), (p - 2) * (p - 3) // 2], float)
    variance = (u * v / counts).sum()
    return float((a @ b) / np.sqrt(variance)) if variance > 1e-18 else 0.0


def weight(z):
    return float(np.clip((z - 2) / 3, 0, 1))


def features(q, se):
    i, j = np.triu_indices(q.shape[1], 1)
    r = q[1:, i, j]
    v = q[0, i, j]
    mean = r.mean(0)
    sd = r.std(0)
    more = np.column_stack(
        (
            se,
            abs(v) * se,
            sd,
            abs(np.sign(r).mean(0)),
            abs(v - mean),
            abs(mean) * se,
            v * mean * sd,
            v * mean * se,
        )
    )
    return np.column_stack((design(q), center_columns(more))) * np.sqrt(len(i))


def comparisons(x, y, seed, pilot=False):
    rng = np.random.default_rng(seed)
    order = np.argsort(-y, kind="stable")
    cut = len(y) // 20
    if cut == 0:
        raise ValueError("Too few historical pairs")
    pos = rng.choice(order[:cut], 1024)
    rest = order[cut:]
    if not pilot:
        return x[pos] - x[rng.choice(rest, 1024)]
    hard = rest[np.argsort(-x[rest, 0], kind="stable")[:cut]]
    neg = np.r_[rng.choice(rest, 512), rng.choice(hard, 512)]
    return x[pos] - x[neg]


def fit_experts(differences, penalty=0.01):
    """Each historical draw supplies the same number of positive-negative contrasts."""
    if penalty <= 0 or not np.isfinite(penalty):
        raise ValueError("Positive penalty required")
    result = {}
    for name, cols in EXPERTS.items():
        d = np.ascontiguousarray(differences[:, cols])

        def loss(w):
            score = d @ w
            return (
                np.logaddexp(0, -score).mean() + 0.5 * penalty * (w @ w),
                penalty * w - (expit(-score) @ d) / len(d),
            )

        fit = minimize(
            loss,
            np.zeros(len(cols)),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-7, "ftol": 1e-12},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        w = np.zeros(len(NAMES))
        w[list(cols)] = fit.x
        result[name] = w.tolist()
    return result


def calibrate(gains):
    gains = np.asarray(gains, float)
    if gains.ndim != 2 or gains.shape[1] != len(GRID) or not np.isfinite(gains).all():
        raise ValueError("Expected draw by multiplier matrix")
    utility = (gains - 2 * np.maximum(0, -gains)).mean(0)
    return GRID[int(utility.argmax())]


def blend(local, transfer, a):
    if not 0 <= a <= 1:
        raise ValueError("Transfer weight outside [0,1]")
    return (1 - a) * local + a * transfer


@dataclass
class Prediction:
    scores: dict
    alignment: float
    fraction: float
    agreement: float

    def select(self, keep=None, cap=50, k=100):
        ids = np.arange(len(self.scores["local"]))
        if keep is not None:
            keep = np.asarray(keep)
            if keep.dtype != bool or keep.shape != ids.shape:
                raise ValueError("Use a boolean pair support mask")
            ids = ids[keep]
        if not isinstance(cap, (int, np.integer)) or not 0 <= cap <= k:
            raise ValueError("Invalid cap")
        budget = int(np.floor(cap * self.agreement))
        selected = shortlist(
            self.scores["local"][ids], self.scores["guarded"][ids], k, budget
        )
        return ids[selected]


def shortlist(local, candidate, k, budget):
    """Maximum candidate-score sum under a replacement constraint, stable ties."""
    local = np.asarray(local, float)
    candidate = np.asarray(candidate, float)
    if (
        local.ndim != 1
        or local.shape != candidate.shape
        or not np.isfinite([local, candidate]).all()
    ):
        raise ValueError("Expected aligned finite scores")
    if (
        not all(isinstance(a, (int, np.integer)) for a in [k, budget])
        or not 0 <= budget <= k <= len(local)
        or k < 1
    ):
        raise ValueError("Invalid shortlist length or budget")
    ordered = np.argsort(-candidate, kind="stable")
    base = np.zeros(len(local), bool)
    base[np.argsort(-local, kind="stable")[:k]] = True
    outsiders = ~base[ordered]
    return ordered[~outsiders | (np.cumsum(outsiders) <= budget)][:k]


def concordance(x, y):
    """Proportion of concordant gene neighbourhoods, excluding self."""
    ix = ~np.eye(len(x), dtype=bool)

    def rows(a):
        v = a[ix].reshape(len(x), -1)
        return v - v.mean(1, keepdims=True)

    return float(((rows(x) * rows(y)).sum(1) > 0).mean())


def predict_features(x, z, model, f=1.0):
    experts = {k: unit(x @ np.asarray(model[k], float)) for k in EXPERTS}
    a = weight(z) * float(np.clip((f - 0.55) / 0.25, 0, 1))
    b = a * model["multiplier"]
    experts["alignment_only"] = blend(experts["local"], experts["transfer"], a)
    experts["guarded"] = blend(experts["local"], experts["transfer"], b)
    return Prediction(experts, z, b, a)


def rank(source, references, model=None):
    """Aligned matrices, genes in rows. Return upper triangle in NumPy order."""
    x = np.asarray(source, float)
    if x.ndim != 2 or x.shape[0] != 300 or x.shape[1] not in (10, 20, 30):
        raise ValueError("Use 300 genes and 10, 20 or 30 discovery samples")
    if model is None:
        model = json.loads(Path(__file__).with_name("reliable.json").read_text())
    if model["features"] != list(NAMES) or len(references) != 10:
        raise ValueError("Check feature schema and supply ten aligned references")
    q = stack(x, references)
    z = alignment(q[0], q[1:].mean(0))
    return predict_features(
        features(q, jackknife(x)),
        z,
        model["models"][str(x.shape[1])],
        concordance(q[0], q[1:].mean(0)),
    )
