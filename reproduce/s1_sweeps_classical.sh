#!/usr/bin/env bash
# STAGE 1 -- the two headline sweeps, classical bases only. No torch.
#
#   Dow  : 10 classical bases x 3 seeds, real assay cadence (D = 1 assay
#          step), 7 correction rules per cell            -> 210 rows
#   FCC  : the same 10 bases x 3 seeds x 8 feedback-retention levels,
#          random masking, D = 0                         -> 1680 rows
#
# These two files carry the deployed-band / spread-collapse headline and
# every classical number in Tables 1-2.
# Measured runtime on the paper machine: Dow 280 s, FCC 4243 s (~71 min).
source "$(dirname "$0")/_common.sh"

echo "############ STAGE 1: classical sweeps (Dow + FCC)  SMOKE=$SMOKE"

step "s1 dow classical" \
  "$PY" -u src/run_sparse_lab_dow.py \
    --bases "${CLASSICAL_BASES[@]}" --seeds "${SEEDS[@]}" \
    --L-obs 1 --D-obs 1 --schedules regular \
    --out "$OUT/dow_real_cadence_classical.csv"

step "s1 fcc classical" \
  "$PY" -u src/run_sparse_lab_sweep.py \
    --bases "${CLASSICAL_BASES[@]}" --seeds "${SEEDS[@]}" \
    --schedules random_uniform --retention-pcts "${RETENTIONS[@]}" --D-hours 0 \
    --out "$OUT/fcc_sparse_lab_classical.csv"

echo ""
echo "--- compare against canonical (bit-exact expected for classical bases) ---"
cmp_canon "$OUT/dow_real_cadence_classical.csv" "$REPO/results/sparse_lab/dow_real_cadence_classical.csv"
cmp_canon "$OUT/fcc_sparse_lab_classical.csv"   "$REPO/results/sparse_lab/fcc_sparse_lab_classical.csv"
