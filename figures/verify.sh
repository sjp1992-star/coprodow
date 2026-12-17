#!/usr/bin/env bash
# Redraw the figures into a temporary folder and compare every drawn number with figures/expected/.
# Run from anywhere:  PY=python bash figures/verify.sh
# Figures 2, 3 and 4 and Figure S1 need only the files in this package.  Figures 1, 5 and 6 need the Dow data
# (data/README.md) and, for Figure 1, the FCC data; they are drawn when both are found.
set -euo pipefail
PY=${PY:-python}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
cd "$ROOT"
run() {
  local script=$1; shift
  if ! "$PY" "figures/src/$script" "$OUT" "$@" > "$OUT/${script%.py}.log" 2>&1; then
    cat "$OUT/${script%.py}.log"; echo "figures/verify.sh: $script failed"; exit 1
  fi
}
"$PY" figures/src/prep_fullprec_inputs.py "$OUT/inputs" --fullprec analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv > "$OUT/prep.log" 2>&1 \
  || { cat "$OUT/prep.log"; echo "figures/verify.sh: prep_fullprec_inputs.py failed"; exit 1; }
for f in fcc_sparse_lab_classical_fullprec.csv fcc_mask_repeats_fullprec.csv; do
  cmp -s "$OUT/inputs/$f" "figures/inputs/$f" || { echo "figures/verify.sh: figures/inputs/$f differs"; exit 1; }
done
echo "figures/inputs: both full-precision CSVs regenerated identically"
names=(fig_workflow fig_band_collapse fig_feature_value_v3b fig_age_curves)
run fig_workflow.py
run fig_band_collapse.py
run fig_feature_value_v3b.py
run fig_age_curves.py
DOW=${SOFTSENSOR_DOW_DIR:-data/dow_data}
FCC=${SOFTSENSOR_FCC_CSV:-cep-fcc-benchmark/fcc_normalized_data.csv}
if [[ -f "$DOW/ImpurityDataset_Validation.csv" && -f "$DOW/ImpurityDataSet_Training_OutliersRemoved_fixed.csv" && -f "$FCC" ]]; then
  "$PY" figures/src/make_dow_trace.py "$OUT/private" > "$OUT/make_dow_trace.log" 2>&1 \
    || { cat "$OUT/make_dow_trace.log"; echo "figures/verify.sh: make_dow_trace.py failed"; exit 1; }
  TRACE="$OUT/private/dow_trace_HistGBDT_42.csv"
  run fig_study_design.py --trace "$TRACE"
  run fig_feedback_density_v2.py --fullprec-classical figures/inputs/fcc_sparse_lab_classical_fullprec.csv \
      --fullprec-repeats figures/inputs/fcc_mask_repeats_fullprec.csv --fullprec-csv analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv
  run fig_gain_schedules.py --final --trace "$TRACE"
  names+=(fig_study_design fig_feedback_density_v2 fig_gain_schedules)
else
  echo "figures/verify.sh: Dow or FCC data not found; Figures 1, 5 and 6 skipped"
fi
"$PY" figures/tools/compare_txt.py figures/expected "$OUT" "${names[@]}"
