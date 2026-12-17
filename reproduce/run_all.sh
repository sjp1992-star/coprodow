#!/usr/bin/env bash
# Reproduce the paper end to end.
#
#   bash reproduce/run_all.sh              # every stage (~24 h wall clock)
#   bash reproduce/run_all.sh 0            # verification only (~2 min)
#   bash reproduce/run_all.sh 1 3 4        # pick stages
#   SMOKE=1 bash reproduce/run_all.sh      # 1-2 cells per sweep, ~10 min
#
# Stage 0 verify   paper numbers + invariants from the released CSVs
# Stage 1 classical sweeps (Dow + FCC)                 no torch   ~75 min
# Stage 2 deep / recurrent sweeps                      torch      ~4 h
# Stage 3 robustness + supplementary sweeps            torch part ~13 h
# Stage 4 analysis, macros, figures, PDF                          ~5 min
#
# Long runs: wrap with caffeinate on macOS, e.g.
#   caffeinate -i -s bash reproduce/run_all.sh 1 2 3
source "$(dirname "$0")/_common.sh"

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(0 1 2 3 4)

echo "reproduce: stages ${STAGES[*]}   interpreter $PY   output $OUT   SMOKE=$SMOKE"
"$PY" reproduce/env_check.py || {
  echo "environment incomplete -- fix the items above, or run only stage 0/1 with --no-torch"; exit 1; }

START=$(date +%s)
for s in "${STAGES[@]}"; do
  case "$s" in
    0) bash reproduce/s0_verify.sh ;;
    1) bash reproduce/s1_sweeps_classical.sh ;;
    2) bash reproduce/s2_sweeps_deep.sh ;;
    3) bash reproduce/s3_robustness.sh ;;
    4) bash reproduce/s4_paper_artifacts.sh ;;
    *) echo "unknown stage: $s"; exit 2 ;;
  esac || { echo "stage $s FAILED"; exit 1; }
done
echo ""
echo "=== all requested stages done in $(( ($(date +%s) - START) / 60 )) min ==="
echo "reproduction outputs: $OUT"
