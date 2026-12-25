"""Estimate target tail membership from independent source and bank measurements."""

from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from .predict import stack
from .reliable import features, jackknife, NAMES, alignment, concordance, weight
from .transfer import unit

# All strengths include the two correlation estimators used in 0.3.0.
EXTRA = (
    "source_rank_normal",
    "source_estimator_gap",
    "deletion_floor",
    "source_peak",
    "source_common_leverage",
    "reference_recurrence",
    "reference_peak",
    "rank_concordance",
    "shared_extreme",
    "signed_neighbours",
    "replicated_neighbours",
    "within_bank_profile",
    "bank_disagreement",
    "local_endpoint_agreement",
    "local_relative_strength",
    "bank_relative_strength",
)
COLUMNS = NAMES + EXTRA
BASE = tuple(range(13))
SRC = (0, 1, 2, 3, 4, 13, 14, 21, 22, 23, 24, 25, 35)
SOURCE_EXTRA = (13, 14, 21, 22, 23, 24, 25, 35)
BANK_EXTRA = tuple(i for i in range(13, len(COLUMNS)) if i not in SOURCE_EXTRA)
VIEWS = {
    "local": SRC,
    "base": BASE,
    "old": tuple(range(21)),
    "no_source": BASE + BANK_EXTRA,
    "no_bank": BASE + SOURCE_EXTRA,
    "full": tuple(range(len(COLUMNS))),
}


def _relative(a, i, j):
    r = rankdata(-abs(a), axis=1, method="average")
    return -0.5 * np.log(r[i, j] * r[j, i])


def measure(source, q):
    """Upper triangle features, independent of the intended assay or its values."""
    p, n = source.shape
    i, j = np.triu_indices(p, 1)
    se = jackknife(source)
    parent = features(q, se)
    s = q[0]
    r = q[1:]
    m = r.mean(0)
    a = s[i, j]
    b = m[i, j]
    y = source - source.mean(1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    pearson = (y @ y.T)[i, j]
    normal = 2 * a - pearson
    leverage = (y * y).max(axis=1)
    common = np.zeros_like(a)
    for sample in y.T:
        np.maximum(common, abs(sample[i] * sample[j]), out=common)
    v = r[:, i, j]
    relative = -np.log(rankdata(-abs(v), axis=1, method="average") / len(i))
    coherent = np.sign(v) * np.sign(a)[None, :]
    # Leave the candidate edge out of both neighbour vectors.
    cross = s @ m.T
    norm_s = np.sum(s * s, axis=1)
    norm_m = np.sum(m * m, axis=1)

    def cosine(ii, jj):
        scale = np.sqrt(
            np.maximum((norm_s[ii] - a * a) * (norm_m[jj] - b * b), 1.0e-15)
        )
        return np.clip(cross[ii, jj] / scale, -1, 1)

    profile = (cosine(i, j) + cosine(j, i)) / 2
    diag = np.diag(cross)

    def agreement(ii):
        scale = np.sqrt(
            np.maximum((norm_s[ii] - a * a) * (norm_m[ii] - b * b), 1.0e-15)
        )
        return np.clip((diag[ii] - a * b) / scale, -1, 1)

    shared = agreement(i) + agreement(j)
    new = np.column_stack(
        [
            abs(normal),
            abs(normal - pearson),
            abs(pearson) - se,
            leverage[i] + leverage[j],
            common,
            relative.mean(0),
            relative.max(0),
            (relative * coherent).mean(0),
            np.mean((relative > np.log(20)) * coherent, axis=0),
            profile * np.sign(a),
            profile * a,
            profile * b,
            abs(a - b),
            shared,
            _relative(s, i, j),
            _relative(m, i, j),
        ]
    )
    if not np.isfinite(new).all():
        raise ValueError("Non-finite evidence")
    return np.column_stack([parent, new])


def load_model():
    fit = json.loads(Path(__file__).with_name("tail.json").read_text())
    if fit["columns"] != list(COLUMNS):
        raise ValueError("Incompatible feature order")
    return fit


def probability(x, fit):
    """Apply a portable ensemble of numeric split trees without unpickling."""
    score = np.full(len(x), fit["offset"], float)
    for tree in fit["trees"]:
        nodes = np.asarray(tree)
        loc = np.zeros(len(x), dtype=int)
        for _ in range(fit["depth"]):
            branch = nodes[loc, 0].astype(int)
            left = x[np.arange(len(x)), branch] <= nodes[loc, 1]
            loc = np.where(left, nodes[loc, 2], nodes[loc, 3]).astype(int)
        score += nodes[loc, 4]
    return expit(score)


def combine(transfer, ridge, fraction):
    """Normalize each component on all source pairs before mixing."""
    return unit((1 - fraction) * unit(transfer) + fraction * unit(ridge))


def protected(score, local, z, f, amount):
    """Contract toward the source ranker when source and bank neighbourhoods disagree."""
    if not 0 <= f <= 1 or not 0 <= amount <= 1:
        raise ValueError("Invalid neighbourhood agreement or risk parameter")
    retention = weight(z) * (1 - min(1.0, 2 * amount * (1 - f)))
    return (1 - retention) * unit(local) + retention * unit(score), retention


def rank(source, references, model=None):
    """Return three relative scores on the full 300-gene upper triangle and gate diagnostics."""
    source = np.asarray(source, dtype=float)
    if source.shape != (300, 20) or len(references) != 10:
        raise ValueError(
            "Expected a 300 by 20 source and ten aligned reference studies"
        )
    if model is None:
        model = load_model()
    q = stack(source, references)
    x = measure(source, q)
    mean = q[1:].mean(0)
    f = concordance(q[0], mean)
    z = alignment(q[0], mean)
    local = probability(x, model["experts"]["local"])
    prob = probability(x, model["experts"][model["model"]])
    ridge = x[:, :13] @ model["ridge"]
    raw = combine(prob, ridge, model["ridge_fraction"])
    guarded, r = protected(raw, local, z, f, model["amount"])
    return {
        "local": unit(local),
        "unprotected": raw,
        "protected": guarded,
        "ridge": unit(ridge),
    }, dict(alignment_z=z, neighbour_agreement=f, retention=r)
