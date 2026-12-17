#!/usr/bin/env bash
# STAGE 2 -- deep and recurrent bases (needs torch).
#
#   dow_real_cadence_deep.csv        8 nets x 3 seeds, architecture configs
#                                    carried over from the FCC Optuna search
#                                    (the protocol reported in Section 3)
#   dow_real_cadence_deep_tuned.csv  the same nets re-tuned on Dow; used only
#                                    for the robustness disclosure
#   fcc_sparse_lab_deep.csv          8 nets x 3 seeds x 8 retention levels;
#                                    early stopping sees only the validation
#                                    labels that survive the same retention
#                                    mask (seed s + 2000)
#
# The runners also evaluate two constant-gain rules (obl_constK_0.83 and
# obl_constK_0.74) and add provenance columns; the shipped CSVs keep the
# seven rules and the columns the analysis reads, and the comparison below
# matches rows on their keys.
#
# Measured runtime on the authors' machine: Dow deep about 6 min, Dow tuned
# about 2 min, FCC deep 3.5 to 7 h.
#
# REPRODUCIBILITY NOTE: the network results were computed with torch 2.13.0
# (environment/). Under a different torch build DLinear and the classical
# bases come back bit-exact, but the recurrent nets do not (for example
# GRU, seed 42: static R2 0.356 against 0.419, deterministically across
# repeats), a torch/BLAS version effect, not seed noise. Hence --tol 0.1.
source "$(dirname "$0")/_common.sh"

echo "############ STAGE 2: deep + recurrent sweeps  SMOKE=$SMOKE"

"$PY" -c "import torch" 2>/dev/null || { echo "torch missing -- pip install torch"; exit 1; }

step "s2 dow deep" \
  "$PY" -u src/run_sparse_lab_dow_deep.py \
    --bases "${DEEP_BASES[@]}" --seeds "${SEEDS[@]}" \
    --out "$OUT/dow_real_cadence_deep.csv"

# The tuned variant reads the Dow-Optuna hyper-parameters saved with the
# re-baseline. Re-running the search itself needs optuna:
#   python3 src/tune_deep_dow.py --trials 25 --out results/repro/tuned_dow_deep_hparams.json
TUNED_HP="${DOW_DEEP_HPARAMS:-$REPO/results/sparse_lab/_rebaseline_2026-07-10/tuned_dow_deep_hparams.json}"
if [ -f "$TUNED_HP" ]; then
  step "s2 dow deep tuned" \
    env DOW_DEEP_HPARAMS="$TUNED_HP" \
    "$PY" -u src/run_sparse_lab_dow_deep.py \
      --bases "${DEEP_BASES[@]}" --seeds "${SEEDS[@]}" \
      --out "$OUT/dow_real_cadence_deep_tuned.csv"
else
  echo "    (skipping tuned variant: no hyper-parameter file at $TUNED_HP)"
fi

step "s2 fcc deep" \
  "$PY" -u src/run_sparse_lab_deep.py \
    --bases "${DEEP_BASES[@]}" --seeds "${SEEDS[@]}" \
    --schedules random_uniform --retention-pcts "${RETENTIONS[@]}" --D-hours 0 \
    --out "$OUT/fcc_sparse_lab_deep.csv"

echo ""
echo "--- compare against canonical (tol 0.1: nets are not bit-portable) ---"
cmp_canon "$OUT/dow_real_cadence_deep.csv" "$REPO/results/sparse_lab/dow_real_cadence_deep.csv" 0.1
cmp_canon "$OUT/fcc_sparse_lab_deep.csv"   "$REPO/results/sparse_lab/fcc_sparse_lab_deep.csv" 0.1
