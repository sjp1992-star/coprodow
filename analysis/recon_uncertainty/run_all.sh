#!/usr/bin/env bash
# Every run behind the section "Uncertainty of the reconstructed assay schedule" of the Supplementary Material,
# then the scale-free summaries (OUT/tables/) and the tables (OUT/printed/).
# From the package root, with the Dow files in place (data/README.md):
#     PY=python bash analysis/recon_uncertainty/run_all.sh OUT
# OUT is any local folder. Everything in it except OUT/tables/ and OUT/printed/ holds Dow assay values, value
# errors, RMSE or MAE in the units of the target, or per-assay predictions: keep it private.
# On Linux, run XGBoost from the libc++ build (environment/build_xgb_libcxx.sh; PYTHONPATH as that script prints);
# the stock Linux wheel gives slightly different XGBoost fits from the ones used for the paper.
# Run times on the authors' machine (one process each): intervals 1 min, synthetic recovery 40 min, evidence
# figure 1 min, alternative schedules 5-50 min, model runs of the suspect variants 1.5 h (3 seeds), of the 27
# schedules about 6 h (seed 42), of the tie case 30 min. The model runs are independent and can run in parallel.
set -euo pipefail
PY=${PY:-python}
OUT=${1:?usage: run_all.sh OUT}
export KSF_DISABLE_TORCH_IMPORT=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
A=analysis/recon_uncertainty
mkdir -p "$OUT/logs" "$OUT/alt_analysis"
log() { local name=$1; shift; "$@" 2>&1 | tee "$OUT/logs/$name.log"; }

# reconstruction only (no model fits)
log intervals          "$PY" recon/intervals.py "$OUT/intervals"
log synthetic          "$PY" $A/synthetic.py "$OUT/synthetic"
log suspects_evidence  "$PY" $A/suspects_evidence.py "$OUT/suspects_evidence" "$OUT/intervals/intervals_raw.csv"
log make_alternatives  "$PY" $A/make_alternatives.py "$OUT/alternatives" --intervals "$OUT/intervals/intervals_raw.csv"
log make_tie_case      "$PY" $A/make_tie_case.py "$OUT/ties"

# model runs of the canonical cell (regular schedule, L = 1, D = 1)
log suspects_runs "$PY" $A/run_models.py --recon canonical --out "$OUT/suspects_runs" \
    --variant headline retain scored_not_fed fed_not_scored --det-one-seed --max-minutes 100000
S=""; for n in canonical alt01 alt02 alt03 alt04 alt05 alt06 alt07 alt08 alt09 alt10 alt11 alt12 alt13 alt14 \
               alt15 alt16 alt17 alt18 alt19 alt20 hidden_dense split_all timing_lo timing_hi tol2 tol3; do
  S="$S $OUT/alternatives/$n.pkl"; done
log alt_runs "$PY" $A/run_models.py --recon $S --out "$OUT/alt_runs" --seeds 42 --max-minutes 100000
log tie_runs "$PY" $A/run_models.py --recon "$OUT/alternatives/canonical.pkl" "$OUT/ties/tie_headroom.pkl" \
    --out "$OUT/tie_runs" --seeds 42 --max-minutes 100000

# summaries
log analyze_suspects "$PY" $A/analyze_runs.py suspects "$OUT/suspects_runs/results.csv" "$OUT/suspects_analysis"
log analyze_alt "$PY" $A/analyze_runs.py alternatives "$OUT/alt_runs/results.csv" \
    "$OUT/alternatives/alternatives_meta.csv" "$OUT/alt_analysis" --canon-3seed "$OUT/suspects_runs/results.csv"
log tune_huber "$PY" $A/tune_selection.py --base Huber "$OUT/alternatives" "$OUT/alt_analysis/huber_alpha.csv"
log tune_pls "$PY" $A/tune_selection.py --base PLS "$OUT/alternatives" "$OUT/alt_analysis/pls_ncomp.csv"
log alt_summary "$PY" $A/alt_summary.py "$OUT/alt_analysis" "$OUT/alt_analysis/huber_alpha.csv" \
    "$OUT/alt_analysis/pls_ncomp.csv"
FLIP=$("$PY" -c "import pandas as pd, sys; t = pd.read_csv(sys.argv[1]); print(' '.join(t[t.flip & (t.fam == 'random')].recon))" \
       "$OUT/alt_analysis/alt_summary.csv")      # random schedules whose cross-validated Huber/PLS settings change
log fixed_hyper "$PY" $A/fixed_hyper.py --alternatives "$OUT/alternatives" "$OUT/alt_analysis/fixed_hyper.csv" \
    canonical $FLIP
log fold_edge "$PY" $A/fold_edge.py "$OUT/alternatives" "$OUT/alt_analysis/fold_edge.csv"
log tie_summary "$PY" $A/tie_summary.py "$OUT/tie_runs/results.csv" "$OUT/alt_runs/results.csv" \
    "$OUT/ties/tie_summary.csv"
"$PY" $A/public_tables.py --src "$OUT" --out "$OUT/tables"
"$PY" $A/make_recon_tables.py --tables "$OUT/tables" --out "$OUT/printed" \
    --suspects-full "$OUT/suspects_analysis/suspects_by_base.csv"
