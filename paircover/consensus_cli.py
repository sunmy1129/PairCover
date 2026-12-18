"""Learn source-oriented and tissue-neutral overlapping modules from CSV matrices."""

from dataclasses import asdict, replace
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .cli import read, sha
from .consensus import Consensus, transfer, core, layers, solve
from . import objective, positive


def save(
    source, references, output, size=None, cfg=Consensus(), *, include_positive=False
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    if len(references) < 2:
        raise ValueError("Provide at least two distinct reference studies")
    paths = [source, *references]
    matrices = [read(p) for p in paths]
    common = matrices[0].index
    for a in matrices[1:]:
        common = common.intersection(a.index)
    if size is None:
        size = len(common)
    if size < 8 or size > len(common):
        raise ValueError(f"Use 8 to {len(common)} genes shared by all training studies")
    genes = sorted(
        matrices[0].loc[common].sort_index().var(axis=1).nlargest(size).index
    )
    arrays = [m.loc[genes].to_numpy() for m in matrices]
    seen = set()
    for a in arrays:
        for row in a.T:
            key = hashlib.sha256(
                np.ascontiguousarray(row, dtype="<f8").tobytes()
            ).digest()
            if key in seen:
                raise ValueError("Duplicate expression column across training samples")
            seen.add(key)
    q = layers(arrays[0], arrays[1:])
    result = {
        "settings": asdict(cfg),
        "input_sha256": [sha(p) for p in paths],
        "common": len(common),
        "selected": size,
        "sample_sizes": [x.shape[1] for x in arrays],
    }
    files = {}
    t = transfer(arrays[0], q, cfg)
    average = solve(q**cfg.power, t.seed, replace(cfg, tail=1.0)) if t.trace else t
    for key, f in [("Transfer", t), ("Mean", average), ("Core", core(q, cfg))]:
        metadata = dict(
            status=f.status,
            modules=f.cover.shape[1],
            coverage=float(f.cover.any(1).mean()),
            overlapping=int((f.cover.sum(1) > 1).sum()),
            trace=f.trace,
            moves=f.moves,
            h=f.tail_count,
        )
        if key == "Mean":
            metadata["tail_fraction"] = 1.0
        if f.trace:
            stack = q**cfg.power
            if key == "Core":
                stack = np.concatenate([stack.mean(0, keepdims=True), stack])
            gains = f.correlations - np.array([objective(v, f.seed) for v in stack])
            metadata.update(
                gains=gains.tolist(),
                tail_gain=float(np.sort(gains[1:])[: f.tail_count].mean()),
            )
        result[key] = metadata
        for suffix, m in [("", f.cover), ("_seed", f.seed)]:
            files[key + suffix + ".csv"] = pd.DataFrame(
                m.astype(int),
                index=genes,
                columns=[f"M{i + 1:03d}" for i in range(m.shape[1])],
            )
    if include_positive:
        p = positive.discover(arrays[0], arrays[1:])
        result["Positive"] = dict(
            status=p.status,
            method="Exploratory signed mean, positive part, power 1, at most two memberships",
            trace=p.trace,
            modules=p.cover.shape[1],
            coverage=float(p.cover.any(1).mean()),
        )
        for suffix, m in [("", p.cover), ("_seed", p.seed)]:
            files["Positive" + suffix + ".csv"] = pd.DataFrame(
                m.astype(int),
                index=genes,
                columns=[f"M{i + 1:03d}" for i in range(m.shape[1])],
            )
    payload = json.dumps(result, indent=2, allow_nan=False)
    output.mkdir(parents=True)
    for name, df in files.items():
        df.to_csv(output / name, index_label="gene")
    (output / "audit.json").write_text(payload + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expression", required=True, type=Path)
    p.add_argument("--reference", action="append", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--genes",
        type=int,
        help="Select this many highest-variance source genes from the training intersection",
    )
    p.add_argument(
        "--positive",
        action="store_true",
        help="Also save the exploratory signed co-complex cover",
    )
    args = p.parse_args()
    try:
        result = save(
            args.expression,
            args.reference,
            args.out,
            args.genes,
            include_positive=args.positive,
        )
    except (OSError, ValueError) as e:
        p.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
