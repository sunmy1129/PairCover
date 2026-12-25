"""Project-weighted calibration of historical predictions from a frozen ranking rule."""

import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from paircover import risk
from paircover.calibration import transform

OUT = Path(os.environ.get("CAL_OUT", HERE / "results"))
OUT.mkdir(exist_ok=True, parents=True)
COLS = ["loss", "tie", "gain"]


def old():
    base = ROOT / "risk/results"

    def get(a, b):
        df = pd.concat([pd.read_csv(base / file) for file in [a, b]], ignore_index=True)
        return df.loc[df["mode"].isin(["later", "external"]) & (df.draw < 20)].copy()

    d = get("decisions.csv", "external_decisions.csv")
    e = get("exchange_predictions.csv.gz", "external_predictions.csv.gz")
    assert (
        d.project.nunique() == 13
        and len(d) == 260
        and not set(d.project) & set(risk.load()["projects"])
    )
    return d, e


def fit_one(p, y, groups):
    """Nonnegative common power and centered class offsets with a small identity penalty."""
    X = np.log(np.maximum(np.asarray(p), 1e-12))
    n, c = X.shape
    Y = np.eye(c)[np.asarray(y, int)]
    _, idx, freq = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / (len(freq) * freq[idx])

    def obj(b):
        z = b[0] * X + b[1:]
        r = (softmax(z, axis=1) - Y) * w[:, None]
        delta = b - np.r_[1.0, np.zeros(c)]
        f = w @ (logsumexp(z, axis=1) - (Y * z).sum(1)) + 0.005 * (delta @ delta)
        grad = np.r_[(r * X).sum(), r.sum(0)] + 0.01 * delta
        return f, grad

    result = minimize(
        obj,
        np.r_[1.0, np.zeros(c)],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] + [(None, None)] * c,
        options=dict(ftol=1e-13, gtol=1e-9),
    )
    if not result.success:
        raise RuntimeError(result.message)
    return dict(
        power=float(result.x[0]), bias=result.x[1:].tolist(), rate=(w @ Y).tolist()
    )


def fit(d, e):
    projects = sorted(d.project.unique())
    assert set(projects) == set(e.project) and len(projects) >= 3
    result = dict(projects=projects, selected=[], pooled=[], panel=[])
    for omitted in projects:
        a = d[(d.project != omitted) & (d.changes > 0)]
        b = e[e.project != omitted]
        assert omitted not in set(a.project) | set(b.project)
        p = a.panel_risk.to_numpy()
        result["panel"].append(
            fit_one(np.c_[1 - p, p], a.adaptive < a.ridge, a.project)
        )
        for name, u in [("pooled", b), ("selected", b[b.chosen == 1])]:
            result[name].append(fit_one(u[COLS], u.change + 1, u.project))
    return result


def crosscheck(d, e):
    rows = []
    for name in sorted(d.project.unique()):
        f = fit(d[d.project != name], e[e.project != name])
        assert name not in f["projects"]
        s = e[(e.chosen == 1) & (e.project == name)]
        p = s[COLS].values
        row = dict(
            project=name,
            training=" ".join(f["projects"]),
            n=len(s),
            observed=(s.change == -1).mean(),
        )
        for method, q in [
            ("raw", p),
            ("selected", transform(p, f["selected"])),
            ("pooled", transform(p, f["pooled"])),
        ]:
            row[method] = q[:, 0].mean()
            row[method + "_brier"] = np.mean((q[:, 0] - (s.change.values == -1)) ** 2)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d, e = old()
    f = fit(d, e)
    (OUT / "calibration.json").write_text(json.dumps(f, indent=2) + "\n")
    cv = crosscheck(d, e)
    cv.to_csv(OUT / "development.csv", index=False, float_format="%.12g")
    print(cv.mean(numeric_only=True))
