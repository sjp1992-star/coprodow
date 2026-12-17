#!/usr/bin/env bash
# Rebuilds the four turnaround and missingness tables, text_values.csv and dow_assay_gaps.csv from inputs/ into a
# temporary folder and compares them byte for byte with analysis/delay/expected/.
# Run from the package root:   PY=python bash analysis/delay/verify.sh
set -euo pipefail
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
H=analysis/delay
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" "$H/make_delay_tables.py" --out "$T" > /dev/null
rc=0
for f in "$H"/expected/*; do
  b=$(basename "$f")
  if cmp -s "$T/$b" "$f"; then echo "$b: identical"; else echo "$b: DIFFERS from expected/"; rc=1; fi
done
if [ "$(ls "$T" | wc -l)" -ne "$(ls "$H/expected" | wc -l)" ]; then echo "number of files differs"; rc=1; fi
exit $rc
