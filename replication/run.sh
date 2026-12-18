#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/code:$PWD/replication" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PY=${PY:-python3}
w=${WORK:-.replication}
t=${TARGET:-"$w/tcga"}
case "${1:-offline}" in
offline)
    bash code/replay.sh offline
    "$PY" replication/test_replication.py
    "$PY" replication/test_stability.py
    "$PY" replication/check.py
    "$PY" replication/verify_extra.py ;;
all)
    mkdir -p "$w" "$t" replication/results replication/figures
    "$PY" replication/prepare.py geo "$w"
    "$PY" replication/prefit.py "$w" "$t"
    "$PY" replication/prepare.py targets "$w" "$t"
    Rscript --vanilla code/wgcna.R "$t/wgcna"
    "$PY" replication/recover.py "$w" "$t"
    "$PY" replication/transport.py "$w" "$t"
    "$PY" replication/check.py "$w" "$t"
    "$PY" replication/exact.py "$w" "$t"
    "$PY" replication/ensemble.py "$w" "$t" diagnostic
    "$PY" replication/additional.py "$w" "$t"
    Rscript --vanilla code/wgcna.R "$t/extra_R"
    "$PY" replication/ensemble.py "$w" "$t" followup
    "$PY" replication/verify_extra.py "$t"
    "$PY" replication/plots.py ;;
figures)
    "$PY" replication/plots.py ;;
*) echo "Choose offline, all or figures";exit 2;;
esac
