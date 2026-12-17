#!/usr/bin/env bash
# Rebuilds the tables and text_values.csv from tables/ into a temporary folder and compares them byte for byte with
# analysis/statistics/expected/; then recomputes three result files that need no data and compares the values:
# the FCC cell-level selection effects at 20-50% (fs_cell_level.py, from fs_sweep.csv and the replayed linear cells
# in inputs/) and the two band tables (bands.py, from results/sparse_lab).
# Run from the package root:   PY=python bash analysis/statistics/verify.sh
set -euo pipefail
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
H=analysis/statistics
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" "$H/make_statistics_tables.py" --tables "$H/tables" --out "$T/tables" > /dev/null
rc=0
for f in "$H"/expected/*; do
  b=$(basename "$f")
  if cmp -s "$T/tables/$b" "$f"; then echo "$b: identical"; else echo "$b: DIFFERS from expected/"; rc=1; fi
done
if [ "$(ls "$T/tables" | wc -l)" -ne "$(ls "$H/expected" | wc -l)" ]; then echo "number of files differs"; rc=1; fi
"$PY" "$H/fs_cell_level.py" --fs-csv results/sparse_lab/feature_selection/fs_sweep.csv \
    --replay "$H/inputs/fs_replay_fcc_dense.csv" --levels 20 30 50 --out "$T/fs" > /dev/null
"$PY" "$H/bands.py" --canon results/sparse_lab --out "$T/bands" > /dev/null
if "$PY" - "$T" "$H/tables" <<'PYEOF'
import sys
import numpy as np
import pandas as pd
t, h = sys.argv[1], sys.argv[2]
ok = True
for new, f in (("fs", "fs_effects_cell_level_fcc_dense.csv"), ("bands", "bands_with_without_degenerate.csv"),
               ("bands", "fcc_bands_per_density.csv")):
    a, b = pd.read_csv(f"{t}/{new}/{f}"), pd.read_csv(f"{h}/{f}")
    same = list(a.columns) == list(b.columns) and a.shape == b.shape
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])] if same else []
    txt = [c for c in a.columns if c not in num] if same else []
    same = same and all((a[c].fillna("").astype(str) == b[c].fillna("").astype(str)).all() for c in txt)
    x, y = (a[num].to_numpy(float), b[num].to_numpy(float)) if same else (None, None)
    same = same and bool(np.array_equal(np.isnan(x), np.isnan(y)))
    d = float(np.nanmax(np.abs(x - y), initial=0.0)) if same else float("nan")
    good = same and d < 1e-12
    ok = ok and good
    print(f"{f}: {'same values' if good else 'DIFFERS'} (largest difference {d:.1e})")
sys.exit(0 if ok else 1)
PYEOF
then :; else rc=1; fi
exit $rc
