#!/usr/bin/env bash
# Every run of the model-updating comparison used for the paper, then the summaries in tables/.
# From the package root, with the FCC and Dow data in place (data/README.md):
#     PY=python bash analysis/updating/run_cells.sh OUT
# OUT is any local folder. Its rows.csv files and cache/ folders hold quantities in the units of the target
# (and, with --save-pred, the per-step targets and predictions): keep them private for Dow.
# Run times on the authors' machine: a PLS cell 0.5-5 min, a HistGBDT cell 20 min (FCC 1%) to more than 2 h
# (FCC 10%). The cells are independent and can run in parallel; rows.csv is appended to and the runner resumes.
set -euo pipefail
PY=${PY:-python}
OUT=${1:?usage: run_cells.sh OUT}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 KSF_DISABLE_TORCH_IMPORT=1
run() { "$PY" analysis/updating/updating_run.py "$@"; }
M=$OUT/main; F=$OUT/main_frz; R=$OUT/regime; RF=$OUT/regime_frz

# HistGBDT base: moving-window retraining (mwgb) against the static base with the EMA
for s in 42 52 62; do
  run --process fcc --base HistGBDT --seed $s --density 10 --out-dir $M --scenarios none bias_step gain_step --robust --robust-scenarios none --save-pred
  run --process fcc --base HistGBDT --seed $s --density 10 --out-dir $M --scenarios gain_drift outliers --robust --robust-scenarios outliers --save-pred
  run --process fcc --base HistGBDT --seed $s --density 10 --out-dir $M --families mwgb --scenarios gain_step --sizes -0.5 --save-pred
  run --process fcc --base HistGBDT --seed $s --density 10 --out-dir $M --families mwgb --scenarios gain_drift --sizes -1 --save-pred
done
run --process dow --base HistGBDT --seed 42 --density 1 --out-dir $M --scenarios none bias_step --robust --robust-scenarios none --save-pred
run --process dow --base HistGBDT --seed 42 --density 1 --out-dir $M --scenarios gain_step gain_drift --robust --robust-scenarios none --save-pred
run --process dow --base HistGBDT --seed 42 --density 1 --out-dir $M --scenarios outliers --robust --robust-scenarios outliers --save-pred
run --process dow --base HistGBDT --seed 42 --density 1 --out-dir $M --families mwgb --scenarios gain_step --sizes -0.5 --save-pred
run --process dow --base HistGBDT --seed 42 --density 1 --out-dir $M --families mwgb --scenarios gain_drift --sizes -1 --save-pred
for s in 42 52 62; do
  run --process dow --base HistGBDT --seed $s --density 4 --out-dir $M --scenarios none bias_step gain_step --robust --robust-scenarios none --save-pred
  run --process dow --base HistGBDT --seed $s --density 4 --out-dir $M --scenarios gain_drift outliers --robust --robust-scenarios outliers --save-pred
  run --process dow --base HistGBDT --seed $s --density 4 --out-dir $M --families mwgb --scenarios gain_step --sizes -0.5 --save-pred
  run --process dow --base HistGBDT --seed $s --density 4 --out-dir $M --families mwgb --scenarios gain_drift --sizes -1 --save-pred
done
for s in 42 52 62; do
  run --process fcc --base HistGBDT --seed $s --density 1 --out-dir $M --scenarios none bias_step gain_step gain_drift outliers --robust --robust-scenarios none outliers --save-pred
  run --process fcc --base HistGBDT --seed $s --density 1 --out-dir $M --families mwgb --scenarios gain_step --sizes -0.5 --save-pred
  run --process fcc --base HistGBDT --seed $s --density 1 --out-dir $M --families mwgb --scenarios gain_drift --sizes -1 --save-pred
done
for s in 52 62; do   # Dow at its assay cadence has one feedback record; the outlier draws differ by seed
  run --process dow --base HistGBDT --seed $s --density 1 --out-dir $M --scenarios outliers --robust --robust-scenarios outliers --save-pred
done

# PLS base: EW-RPLS and MW-PLS, and the static PLS with the EMA tuned the same way (frz)
for s in 42 52 62; do for pd in "fcc 10" "fcc 1" "dow 1" "dow 4"; do set -- $pd
  run --process $1 --base PLS --seed $s --density $2 --out-dir $M --oracle-grid --robust --save-pred
  run --process $1 --base PLS --seed $s --density $2 --out-dir $M --scenarios gain_step --sizes -0.5 --oracle-grid --save-pred
  run --process $1 --base PLS --seed $s --density $2 --out-dir $M --scenarios gain_drift --sizes -1 --oracle-grid --save-pred
  run --process $1 --base PLS --families frz --seed $s --density $2 --out-dir $F --oracle-grid --robust --robust-scenarios none outliers --save-pred
  run --process $1 --base PLS --families frz --seed $s --density $2 --out-dir $F --scenarios gain_step --sizes -0.5 --oracle-grid --save-pred
  run --process $1 --base PLS --families frz --seed $s --density $2 --out-dir $F --scenarios gain_drift --sizes -1 --oracle-grid --save-pred
done; done
# static HistGBDT with the EMA tuned the same way (frzgb)
for s in 42 52 62; do for pd in "fcc 10" "fcc 1" "dow 1" "dow 4"; do set -- $pd
  run --process $1 --base HistGBDT --families frzgb --seed $s --density $2 --out-dir $F --robust --robust-scenarios none outliers --save-pred
  if [ "$1$2" != "dow1" ] || [ "$s" = 42 ]; then
    run --process $1 --base HistGBDT --families frzgb --seed $s --density $2 --out-dir $F --scenarios gain_step --sizes -0.5 --save-pred
    run --process $1 --base HistGBDT --families frzgb --seed $s --density $2 --out-dir $F --scenarios gain_drift --sizes -1 --save-pred
  fi
done; done

# drift-size sweep with the PLS base
for pd in "dow:1 2 3 4 6" "fcc:50 20 10 5 2 1"; do proc=${pd%%:*}; dens=${pd#*:}
  for s in 42 52 62; do for d in $dens; do
    run --process $proc --base PLS --seed $s --density $d --out-dir $R --scenarios none gain_step gain_drift --sizes 0.25 0.5 1 2 4
    run --process $proc --base PLS --seed $s --density $d --out-dir $R --scenarios bias_step --sizes 0.5 1 2
    run --process $proc --base PLS --seed $s --density $d --out-dir $R --scenarios gain_step gain_drift --sizes -0.25 -0.5 -1
    run --process $proc --base PLS --families frz --seed $s --density $d --out-dir $RF --scenarios none gain_step gain_drift --sizes 0.25 0.5 1 2 4
    run --process $proc --base PLS --families frz --seed $s --density $d --out-dir $RF --scenarios gain_step gain_drift --sizes -0.25 -0.5 -1
    run --process $proc --base PLS --families frz --seed $s --density $d --out-dir $RF --scenarios bias_step --sizes 0.5 1 2
  done; done
done

# summaries (scale-free) and the tables
"$PY" analysis/updating/updating_analyze.py --rows $M/rows.csv $F/rows.csv --cache $M/cache $F/cache --out $OUT/tables
"$PY" analysis/updating/updating_regime.py --rows $R/rows.csv $RF/rows.csv --out $OUT/tables --no-fig
"$PY" analysis/updating/cell_summary.py --rows $M/rows.csv --out $OUT/tables/cells.csv
"$PY" analysis/updating/make_updating_tables.py --tables $OUT/tables --out $OUT/printed
