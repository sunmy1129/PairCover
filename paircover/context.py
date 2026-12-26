"""Edge-excluded neighbourhood evidence across an auxiliary expression archive."""

import numpy as np

I, J = np.triu_indices(300, 1)
MARGINAL = (
    "observed",
    "mean_abs",
    "signed_mean",
    "sd_signed",
    "tail_rate",
    "signed_tail_rate",
    "mean_margin",
    "lower_abs",
    "upper_abs",
)
CONTEXT = (
    "weak_cos",
    "mean_cos",
    "similarity_sd",
    "effective",
    "local_abs",
    "local_signed",
    "local_rate",
    "local_signed_rate",
    "local_margin",
    "concordant",
    "contrast",
    "dispersion",
)


def normalize(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 3:
        raise ValueError("Expected a genes by profiles matrix")
    valid = np.isfinite(x).all(axis=1)
    if (np.isfinite(x).any(axis=1) & ~valid).any():
        raise ValueError("Partially observed gene")
    z = np.where(valid[:, None], x, 0.0)
    z -= z.mean(1, keepdims=True)
    d = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, d, out=np.zeros_like(z), where=d > 1e-12)


def endpoint_cosines(S, A, ok, i, j):
    """Cosines on measurable third genes. S and A are symmetric with zero diagonals."""
    dot = np.einsum("ij,ij->i", S, A)
    a2 = np.einsum("ij,ij->i", A, A)
    s2 = np.einsum("ij,ij,j->i", S, S, ok)
    a = A[i, j]
    s = S[i, j]

    def one(k):
        den = np.sqrt(np.maximum(0, a2[k] - a * a) * np.maximum(0, s2[k] - s * s))
        return np.clip(
            np.divide(dot[k] - s * a, den, out=np.zeros_like(a), where=den > 1e-9),
            -1,
            1,
        )

    return one(i), one(j)


def archive_features(x, archive, pool, *, normalized=False):
    """archive contains 300-row panels. A wholly missing row denotes an absent gene."""
    pool = np.asarray(pool)
    if (
        np.shape(x) != (300, 20)
        or not np.isfinite(x).all()
        or pool.ndim != 1
        or pool.dtype.kind not in "ui"
        or (pool < 0).any()
        or (pool >= len(I)).any()
    ):
        raise ValueError("Check source dimensions, finite values and pool indices")
    z = normalize(x)
    S = z @ z.T
    if (S.diagonal() < 0.5).any():
        raise ValueError("Constant source gene")
    np.fill_diagonal(S, 0)
    i, j = I[pool], J[pool]
    sign = np.sign(S[i, j])
    records = []
    for matrix in archive:
        if len(matrix) != 300:
            raise ValueError("Each study must follow the source gene order")
        r = matrix if normalized else normalize(matrix)
        A = r @ r.T
        ok = A.diagonal() > 0.5
        np.fill_diagonal(A, 0)
        valid = ok[i] & ok[j]
        if ok.sum() < 10:
            valid[:] = False
        size = int(ok.sum())
        vals = np.abs(A[I, J])
        # Exclude unavailable pairs when locating the reference tail.
        k = max(1, size * (size - 1) // 40)
        cut = np.partition(vals, len(vals) - k)[-k]
        a, b = endpoint_cosines(S, A, ok, i, j)
        records.append(
            (valid, A[i, j], np.full(len(i), cut), np.minimum(a, b), (a + b) / 2)
        )
    if not records:
        raise ValueError("Empty auxiliary archive")
    obs, c, cuts, weak, avg = np.array(records).transpose(1, 0, 2)
    n = obs.sum(0)
    abs_c = np.abs(c)
    signed = c * sign
    vote = (abs_c >= cuts).astype(float)
    sv = vote * np.sign(signed)
    margin = abs_c - cuts
    u = obs / np.maximum(1, n)

    def mean(v):
        return (v * u).sum(0)

    def dev(v):
        return np.sqrt(mean((v - mean(v)) ** 2))

    values = np.sort(np.where(obs > 0, abs_c, 2.0), axis=0)

    def quant(p):
        a = values[(np.maximum(0, n - 1) * p).astype(int), np.arange(len(i))]
        return np.where(n > 0, a, 0.0)

    base = [
        n / len(records),
        mean(abs_c),
        mean(signed),
        dev(signed),
        mean(vote),
        mean(sv),
        mean(margin),
        quant(0.2),
        quant(0.8),
    ]
    weight = obs * (0.05 + np.maximum(weak, 0)) ** 2
    weight /= np.maximum(weight.sum(0), 1e-12)

    def local(v):
        return (v * weight).sum(0)

    effective = np.where(n > 0, 1 / np.maximum(1, n * (weight * weight).sum(0)), 0.0)
    extra = [
        mean(weak),
        mean(avg),
        dev(weak),
        effective,
        local(abs_c),
        local(signed),
        local(vote),
        local(sv),
        local(margin),
        mean(np.maximum(weak, 0) * signed),
        local(abs_c) - mean(abs_c),
        np.sqrt(local((signed - local(signed)) ** 2)),
    ]
    return np.column_stack(base + extra).astype("f4")
