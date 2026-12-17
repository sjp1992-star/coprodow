#!/usr/bin/env bash
# STAGE 3 -- the robustness and supplementary sweeps.
#
#   FE ablation            lag depth {0,1,5}
#   Variable selection     9 selectors x 6 bases x 9 environments
#   E1 delay sensitivity   D in {1,2,3} assay steps
#   E3/E4 decoupling       training vs feedback density
#   E5 mask repeats        7 extra mask seeds (the ten-mask analyses)
#   Schedule shapes        regular/jittered/block/dow_matched
#   Spike sensitivity      --keep-spikes disclosure
#
# Measured runtime on the authors' machine: FS sweep 10698 s, E1 and E3-E5
# about 23000 s, schedule shapes 2176 s -> roughly 10 h in total.
source "$(dirname "$0")/_common.sh"

echo "############ STAGE 3: robustness / supplementary sweeps  SMOKE=$SMOKE"

step "s3 fe ablation" \
  "$PY" -u src/run_fe_ablation_dow.py --out "$OUT/dow_fe_ablation.csv"

FS_EXTRA=()
if [ "$SMOKE" = "1" ]; then
  FS_EXTRA=(--dataset dow --bases Ridge --fs-methods all lasso)
fi

step "s3 fs sweep" \
  "$PY" -u src/run_feature_selection_sweep.py \
    --seeds "${SEEDS[@]}" "${FS_EXTRA[@]+"${FS_EXTRA[@]}"}" \
    --out "$OUT/feature_selection/fs_sweep.csv"

step "s3 e1 delay sensitivity" \
  "$PY" -u src/run_sparse_lab_dow.py \
    --bases "${CLASSICAL_BASES[@]}" --seeds "${SEEDS[@]}" \
    --L-obs 1 --D-obs 1 2 3 --schedules regular \
    --out "$OUT/dow_delay_sensitivity.csv"

step "s3 e3 decouple trainfix50" \
  "$PY" -u src/run_sparse_lab_sweep.py \
    --bases "${FCC_CLASSICAL_9[@]}" --seeds "${SEEDS[@]}" \
    --schedules random_uniform --retention-pcts "${RETENTIONS[@]}" \
    --train-retention-fix 50 --D-hours 0 \
    --out "$OUT/fcc_decouple_trainfix50.csv"

step "s3 e4 decouple feedfix50" \
  "$PY" -u src/run_sparse_lab_sweep.py \
    --bases "${FCC_CLASSICAL_9[@]}" --seeds "${SEEDS[@]}" \
    --schedules random_uniform --retention-pcts "${RETENTIONS[@]}" \
    --feedback-retention-fix 50 --D-hours 0 \
    --out "$OUT/fcc_decouple_feedfix50.csv"

MASK_SEEDS=(72 82 92 102 112 122 132)
[ "$SMOKE" = "1" ] && MASK_SEEDS=(72)
step "s3 e5 mask repeats" \
  "$PY" -u src/run_sparse_lab_sweep.py \
    --bases "${FCC_CLASSICAL_9[@]}" --seeds "${MASK_SEEDS[@]}" \
    --schedules random_uniform --retention-pcts "${RETENTIONS[@]}" --D-hours 0 \
    --out "$OUT/fcc_mask_repeats.csv"

SCHEDS=(regular jittered block dow_matched)
[ "$SMOKE" = "1" ] && SCHEDS=(regular block)
step "s3 schedule shapes" \
  "$PY" -u src/run_sparse_lab_sweep.py \
    --bases "${FCC_CLASSICAL_9[@]}" --seeds "${SEEDS[@]}" \
    --schedules "${SCHEDS[@]}" \
    --out "$OUT/fcc_schedule_shapes.csv"

step "s3 spike sensitivity" \
  "$PY" -u src/run_sparse_lab_dow.py \
    --bases "${CLASSICAL_BASES[@]}" --seeds "${SEEDS[@]}" \
    --L-obs 1 --D-obs 1 --schedules regular --keep-spikes \
    --out "$OUT/dow_spike_sensitivity.csv"

# The consensus analyser has a hard-coded canonical output path (it appends
# to the fs_consensus.csv it finds), so it is opt-in.
if [ "${ALLOW_INPLACE:-0}" = "1" ]; then
  step "s3 consensus selection (writes canonical path)" "$PY" -u src/analyze_consensus_selection.py
else
  echo ""
  echo "    (skipped: analyze_consensus_selection.py writes into results/sparse_lab/"
  echo "     directly and APPENDS to fs_consensus.csv. Re-run it with ALLOW_INPLACE=1"
  echo "     after moving the existing file aside.)"
fi

echo ""
echo "--- compare against canonical ---"
for f in dow_fe_ablation dow_delay_sensitivity \
         fcc_decouple_trainfix50 fcc_decouple_feedfix50 fcc_mask_repeats \
         fcc_schedule_shapes dow_spike_sensitivity; do
  [ -f "$OUT/$f.csv" ] && cmp_canon "$OUT/$f.csv" "$REPO/results/sparse_lab/$f.csv"
done
[ -f "$OUT/feature_selection/fs_sweep.csv" ] && \
  cmp_canon "$OUT/feature_selection/fs_sweep.csv" "$REPO/results/sparse_lab/feature_selection/fs_sweep.csv"
