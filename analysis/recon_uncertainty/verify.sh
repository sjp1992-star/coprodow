#!/usr/bin/env bash
# Rebuilds the three tables of the assay-schedule uncertainty section and text_values.csv from tables/ into a
# temporary folder and compares them byte for byte with analysis/recon_uncertainty/expected/.
# Run from the package root:   PY=python bash analysis/recon_uncertainty/verify.sh
set -euo pipefail
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
H=analysis/recon_uncertainty
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" "$H/make_recon_tables.py" --tables "$H/tables" --out "$T" > /dev/null
rc=0
for f in "$H"/expected/*; do
  b=$(basename "$f")
  if cmp -s "$T/$b" "$f"; then echo "$b: identical"; else echo "$b: DIFFERS from expected/"; rc=1; fi
done
if [ "$(ls "$T" | wc -l)" -ne "$(ls "$H/expected" | wc -l)" ]; then echo "number of files differs"; rc=1; fi
exit $rc
