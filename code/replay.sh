#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=${PY:-python3}
w=${WORK:-.work}
case "${1:-offline}" in
offline)
    "$PY" -m unittest discover -s tests
    "$PY" code/check.py
    ;;
all)
    mkdir -p "$w" results figures
    "$PY" code/fetch.py "$w"
    "$PY" code/data.py "$w" development
    "$PY" code/develop.py "$w/old"
    "$PY" code/contrast.py "$w/old"
    "$PY" code/learn.py
    "$PY" code/data.py "$w" sources
    "$PY" code/train.py "$w"
    bash code/runs.sh "$w" thyroid prostate ovary melanoma gastric kidney
    "$PY" code/data.py "$w" targets
    "$PY" code/evaluate.py "$w"
    "$PY" code/protein.py "$w"
    "$PY" code/extra.py "$w"
    "$PY" code/filtering.py "$w"
    "$PY" code/stress.py "$w"
    "$PY" code/figures.py
    "$PY" code/check.py "$w"
    ;;
*) echo "Specify offline or all";exit 2;;
esac
