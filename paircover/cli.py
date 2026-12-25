"""Discover overlapping modules or evaluate a saved membership on another expression panel."""

import argparse, csv, json, hashlib
from dataclasses import asdict, replace
from paircover.robust import robust
from pathlib import Path
import numpy as np
import pandas as pd
from paircover import Config, discover, objective, shared


def read(p, membership=False):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    if (
        not header
        or len(set(header)) != len(header)
        or any(not s.strip() for s in header[1:])
    ):
        raise ValueError("Missing or duplicated column IDs")
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    ids = df.iloc[:, 0].str.strip()
    if not len(df) or (ids == "").any() or ids.duplicated().any():
        raise ValueError("Use unique nonempty gene IDs")
    x = df.iloc[:, 1:].astype(float)
    x.index = ids
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Nonfinite data")
    if membership:
        if not x.isin([0, 1]).all().all():
            raise ValueError("Use binary memberships")
        return x.astype(bool)
    if min(x.shape) < 8 or (np.ptp(x.to_numpy(), axis=1) == 0).any():
        raise ValueError("Require at least 8 genes, 8 samples and no constant genes")
    return x.sort_index().sort_index(axis=1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(p, out, cfg=Config(), experimental=False):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    data = read(p)
    adjustment = None
    if experimental:
        cfg = replace(cfg, power=2.0)
        f, adjustment = robust(data.values, cfg)
    else:
        f = discover(data.values, cfg)
    summary = dict(
        method="PairCover",
        settings=asdict(cfg),
        experimental=experimental,
        adjustment=adjustment,
        source_sha256=sha(p),
        genes=len(data),
        samples=data.shape[1],
        status=f.status,
        rank=f.rank,
        spectral_weight=f.weight,
        spike_ratio=f.spike,
        initial_cut=f.cutoff,
        modules=f.cover.shape[1],
        coverage=float(f.cover.any(1).mean()),
        multi_fraction=float((f.cover.sum(1) > 1).mean()),
        converged=f.converged,
        objective=f.trace,
        moves=f.moves,
    )
    payload = json.dumps(summary, indent=2, allow_nan=False)
    out.mkdir(parents=True)
    names = [f"M{j + 1:03d}" for j in range(f.cover.shape[1])]
    for name, m in [("membership", f.cover), ("initial", f.initial)]:
        pd.DataFrame(m.astype(int), index=data.index, columns=names).to_csv(
            out / (name + ".csv"), index_label="gene"
        )
    pd.DataFrame(
        dict(
            gene=data.index,
            n_modules=f.cover.sum(axis=1),
            modules=["|".join(names[j] for j in np.flatnonzero(v)) for v in f.cover],
        )
    ).to_csv(out / "genes.csv", index=False)
    (out / "summary.json").write_text(payload + "\n")
    return summary


def measure(p, target):
    m = read(p, True)
    y = read(target)
    ids = m.index.intersection(y.index).sort_values()
    if len(ids) < 8:
        raise ValueError("Fewer than 8 mapped genes")
    b = m.loc[ids].to_numpy()
    val = objective(np.abs(np.corrcoef(y.loc[ids].values)), b)
    return dict(
        membership_sha256=sha(p),
        target_sha256=sha(target),
        genes=len(m),
        mapped=len(ids),
        pairs=len(ids) * (len(ids) - 1) // 2,
        coverage=float(shared(b).any(1).mean()),
        score=float(val) if np.isfinite(val) else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("discover")
    run.add_argument("--expression", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--min-size", type=int, default=5)
    run.add_argument("--hard", action="store_true")
    run.add_argument(
        "--experimental",
        action="store_true",
        help="Exploratory leverage adjustment, not primary benchmark",
    )
    score = sub.add_parser("score")
    score.add_argument("--membership", type=Path, required=True)
    score.add_argument("--target", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.cmd == "discover":
            info = save(
                a.expression,
                a.out,
                Config(min_size=a.min_size, max_memberships=1 if a.hard else 2),
                experimental=a.experimental,
            )
        else:
            info = measure(a.membership, a.target)
    except (OSError, ValueError) as e:
        p.error(str(e))
    print(json.dumps(info, indent=2, allow_nan=False))
