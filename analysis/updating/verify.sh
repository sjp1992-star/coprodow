#!/usr/bin/env bash
# Rebuilds the three tables of the model-updating comparison and text_values.csv from tables/ into a temporary
# folder and compares them byte for byte with analysis/updating/expected/. Also checks that the clean control of
# the comparison reproduces results/sparse_lab/ (inside make_updating_tables.py).
# Run from the package root:   PY=python bash analysis/updating/verify.sh
set -euo pipefail
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
H=analysis/updating
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" "$H/make_updating_tables.py" --tables "$H/tables" --results results/sparse_lab --out "$T" > /dev/null
rc=0
for f in "$H"/expected/*; do
  b=$(basename "$f")
  if cmp -s "$T/$b" "$f"; then echo "$b: identical"; else echo "$b: DIFFERS from expected/"; rc=1; fi
done
if [ "$(ls "$T" | wc -l)" -ne "$(ls "$H/expected" | wc -l)" ]; then echo "number of files differs"; rc=1; fi
exit $rc
