# Model updating under injected drift

The scripts behind the supplementary tables `tab:supp_drift_main` (the comparison that Section 4.5 summarises), `tab:supp_drift_ema` and `tab:supp_drift_threshold`, and the numbers that Section 4.5 and the supplementary section "Model updating under injected drift" quote. The design (methods, scenarios, feedback settings, scoring, innovation clip) is described in that supplementary section.

| Path | Content |
|---|---|
| `updating_core.py` | The methods: kernel PLS, exponentially weighted recursive PLS (EW-RPLS), moving-window PLS (MW-PLS), moving-window retraining (MW-HistGBDT), the training-calibrated EMA as a stream with the innovation clip, the causal deployment simulation, selection on training data by forward simulation, and the injected drift. It uses the released operators of `src/` and changes none of them. |
| `updating_run.py` | One cell (process, base, seed, feedback density) for the chosen scenarios and methods; appends to `rows.csv` and writes a cache. |
| `run_cells.sh` | Every run used for the paper, then the summaries and the tables. |
| `updating_analyze.py` | Paired comparisons over the feedback masks: `vs_ema.csv`, `robust.csv`, `excess.csv` and further files the paper does not use. |
| `updating_regime.py` | The drift-size sweep with the PLS base: `regime_<scenario>*.csv`, among them the `_breakeven` files. |
| `cell_summary.py` | Per cell: α̂, number of PLS components, numbers of training labels, returned labels and scored steps, and the R² of the static base and of the EMA without injected drift. |
| `updating_tests.py` | Kernel PLS against scikit-learn, recursive and moving-window PLS against batch PLS, the EMA stream against the released corrector, causality of the simulation, and the FCC 10% PLS cell against `results/sparse_lab/`. |
| `make_updating_tables.py` | The three tables and `text_values.csv` (every number the text quotes from these files, as printed, with its definition). It also checks that the control without injected drift reproduces `results/sparse_lab/`. |
| `tables/` | The summaries of the runs used for the paper: relative changes of MSE, R², excess MSE as a percentage of the clean MSE, thresholds of the sweep, α̂ and counts. |
| `expected/` | The outputs of `make_updating_tables.py`. The Supplementary Material prints `tab:supp_drift_ema` and `tab:supp_drift_threshold` (Tables S25 and S26) with fewer columns. |
| `verify.sh` | Rebuilds `expected/` from `tables/` into a temporary folder and compares the files byte for byte. |

## Tables from the shipped summaries (seconds)

```
python analysis/updating/make_updating_tables.py --out <folder>
PY=python bash analysis/updating/verify.sh
```

## The runs (need the data)

From the package root, with the FCC and Dow data in place (`data/README.md`):

```
python analysis/updating/updating_tests.py          # seconds; --quick skips the FCC cell
PY=python bash analysis/updating/run_cells.sh OUT
```

`run_cells.sh` runs every cell, then writes the summaries to `OUT/tables/` and the tables to `OUT/printed/`. A PLS cell takes 0.5 to 5 minutes, a HistGBDT cell 20 minutes (FCC 1%) to more than 2 hours (FCC 10%); the cells are independent and can run in parallel. The `rows.csv` files and `cache/` folders in `OUT`, and `OUT/tables/rows_dedup.csv`, hold quantities in the units of the target and, with `--save-pred`, the per-step targets and predictions: keep them private for Dow. The summaries shipped in `tables/` hold none of these.

The runs used for the paper were computed on macOS (arm64) in the pinned environment; the same runs on Linux (x86-64) give summaries that agree within 1e-9.
