#!/usr/bin/env bash
# Rebuilds the thinning, age-aware and rule tables and text_values.csv from tables/ and inputs/ into a temporary
# folder and compares them byte for byte with analysis/correctors/expected/; then recomputes the per-base Dow
# summary inputs/dow_18models_rules_persistence.csv from the per-cell file and compares the values.
# Run from the package root:   PY=python bash analysis/correctors/verify.sh
set -euo pipefail
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
H=analysis/correctors
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" "$H/make_correctors_tables.py" --out "$T/tables" > /dev/null
rc=0
for f in "$H"/expected/*; do
  b=$(basename "$f")
  if cmp -s "$T/tables/$b" "$f"; then echo "$b: identical"; else echo "$b: DIFFERS from expected/"; rc=1; fi
done
if [ "$(ls "$T/tables" | wc -l)" -ne "$(ls "$H/expected" | wc -l)" ]; then echo "number of files differs"; rc=1; fi
"$PY" "$H/reduce_dow_rules.py" --out "$T/reduce" > /dev/null
if "$PY" - "$T/reduce/dow_18models_rules_persistence.csv" "$H/inputs/dow_18models_rules_persistence.csv" <<'PYEOF'
import sys
import pandas as pd
a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
same = list(a.columns) == list(b.columns) and list(a.base_model) == list(b.base_model)
same = same and (a["alpha_hat(seeds)"] == b["alpha_hat(seeds)"]).all()
num = [c for c in a.columns if c not in ("base_model", "alpha_hat(seeds)")]
d = float((a[num] - b[num]).abs().to_numpy().max())
print(f"dow_18models_rules_persistence.csv: {'same values' if same and d < 1e-12 else 'DIFFERS'} (largest difference {d:.1e})")
sys.exit(0 if same and d < 1e-12 else 1)
PYEOF
then :; else rc=1; fi
exit $rc
