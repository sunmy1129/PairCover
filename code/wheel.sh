#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/code"
PY=${PY:-python3}
BUILD=${BUILD_PY:-python3}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/paircover-learn.XXXXXX")
"$BUILD" -m pip wheel --no-build-isolation --no-deps --no-index . --wheel-dir packages
version=$("$PY" -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
"$BUILD" -m pip install --no-deps --no-index --target "$tmp" "packages/paircover-$version-py3-none-any.whl"
"$PY" code/demo.py "$tmp/example"
cd "$tmp";export PYTHONPATH="$PWD"
"$PY" bin/paircover-learn --expression example/source.csv --reference example/one.csv --reference example/two.csv --out result
"$PY" bin/paircover score --membership result/membership.csv --target example/target.csv
