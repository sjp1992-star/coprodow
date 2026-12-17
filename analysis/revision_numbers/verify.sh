#!/usr/bin/env bash
# Regenerates the revision macros, the two FCC supplementary tables and the Dow re-tuning summary from the shipped
# inputs into a temporary folder and compares them byte for byte with analysis/revision_numbers/expected/.
# The interval marks of the per-base table are read from analysis/statistics/tables/.
# Run from the package root:   PY=python bash analysis/revision_numbers/verify.sh
set -euo pipefail
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
H=analysis/revision_numbers
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" "$H/dow_retune_summary.py" --out "$T/dow_retune_summary.json" > /dev/null
"$PY" "$H/build_revision_numbers.py" --dow-retune "$T/dow_retune_summary.json" --out "$T" > "$T/build.log"
"$PY" "$H/round_up_bounds.py" "$T" > /dev/null
"$PY" "$H/add_interval_marks.py" "$T" > /dev/null
rc=0
for f in revision_numbers.tex revision_numbers.json supp_fcc_persistence.tex supp_fcc_skill_base.tex dow_retune_summary.json; do
  if cmp -s "$T/$f" "$H/expected/$f"; then echo "$f: identical"; else echo "$f: DIFFERS from expected/"; rc=1; fi
done
exit $rc
