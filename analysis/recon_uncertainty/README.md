# Uncertainty of the reconstructed Dow assay schedule

The scripts behind the Supplementary Material section "Uncertainty of the reconstructed assay schedule" (Tables `tab:supp_recon_synthetic`, `tab:supp_alternatives` and `tab:supp_suspects`, Figure `fig:supp_suspects`), the numbers that section and the section on the assay reconstruction quote from them, and the related sentences of Section 3.4. The reconstruction itself, its feasible intervals and the reconstruction manifest are produced by the scripts in `recon/` (`intervals.py`, `build_manifest.py`, `recon_checks.py`); the scripts here read the Dow files through `recon/t4lib.py` and the released code in `src/`, which they do not change.

| Path | Content |
|---|---|
| `synthetic.py` | Synthetic recovery check: four designs of known schedules, interpolated, rounded and stored like the released column, recovered with the same algorithm, 20 replicates per design and split. |
| `make_alternatives.py` | Twenty alternative schedules consistent with the released column (times resampled within their feasible intervals, undetectable assays added) and six bounding cases. |
| `make_tie_case.py` | The recovery with a 1e-6 relative headroom on the rounding tolerance (rounding ties). |
| `suspects_evidence.py` | Figure `fig:supp_suspects` and the evidence for the two suspect validation assays (ratios, gaps, input z-scores). Uses `figures/tools/cep_figstyle.py`. |
| `run_models.py`, `ext_common.py` | The canonical Dow cell (regular schedule, L = 1, D = 1) on a given schedule, with the suspect-handling variants; the released `make_base`, `oof_base_residuals`, `RecursiveResidualCorrector` and `sparse_lab`. |
| `analyze_runs.py`, `mdtable.py` | Summaries of the runs: suspect variants per base, alternative schedules per base and per schedule. |
| `tune_selection.py` | The Huber and PLS hyperparameters that the released cross-validation selects on each schedule. |
| `alt_summary.py` | One row per schedule: feedback cadence, scored gaps, persistence, deployed R² per base, rank correlation, selected hyperparameters. |
| `fixed_hyper.py`, `fold_edge.py` | Static R² of Huber and PLS with fixed hyperparameters; where the largest training target falls relative to the cross-validation folds. |
| `tie_summary.py` | The tie case against the canonical schedule. |
| `public_tables.py` | Writes the scale-free summaries in `tables/` from the full outputs of a run. |
| `make_recon_tables.py` | The three tables and `text_values.csv` (every number the text quotes from these files, as printed, with its definition). |
| `run_all.sh` | Every run used for the paper, then the summaries and the tables. |
| `tables/` | The scale-free summaries of the runs used for the paper (see below). |
| `expected/` | The outputs of `make_recon_tables.py` from `tables/`. |
| `verify.sh` | Rebuilds `expected/` from `tables/` into a temporary folder and compares the files byte for byte. |

## Tables from the shipped summaries (seconds)

```
python analysis/recon_uncertainty/make_recon_tables.py --out <folder>
PY=python bash analysis/recon_uncertainty/verify.sh
```

`tables/` holds only scale-free quantities: shares, counts, gaps and times in hours or minutes, R², MSE reductions, rank correlations, ranks of the mean absolute error, calibrated gains, hyperparameter settings, ratios of two assay values and z-scores of process inputs. The printed Table `tab:supp_suspects` also gives the deployed mean absolute error, which is in the units of the target; from `tables/` the script writes that table without the two MAE columns, and with `--suspects-full <suspects_by_base.csv of a rerun>` it writes the printed table. Three further printed quantities are in the units of the target and come only from a rerun: the feasible value ranges of the two suspect assays and their recovered values (`suspects_summary.csv`), the largest training target in the model set, and the rise of the mean absolute error when the 30 July assay is retained (`suspects_by_base.csv`). The positions of the largest training target relative to the cross-validation folds are written by `fold_edge.py` from the schedules.

## The runs (need the Dow files)

From the package root, with the Dow files in place (`data/README.md`):

```
PY=python bash analysis/recon_uncertainty/run_all.sh OUT
```

`run_all.sh` runs every step in sequence and lists the run times. Everything it writes to `OUT`, except `OUT/tables/` and `OUT/printed/`, holds Dow assay values, value errors, RMSE or MAE in the units of the target, or per-assay predictions: keep it private. On Linux, run it with the libc++ build of XGBoost (`environment/build_xgb_libcxx.sh`); the stock Linux wheel gives slightly different XGBoost fits.

The runs used for the paper were computed on macOS (arm64) in the pinned environment. On Linux (x86-64) the feasible intervals and the six bounding cases are the same. Of the twenty random schedules, three are sampled differently (an accept/reject decision of a linear program falls the other way; on one of them the cross-validated Huber and PLS settings change as well) and three others differ by a few seconds in one resampled time, so the Linux counterparts of the ranges in Table `tab:supp_alternatives` differ slightly. In the synthetic recovery check, 49 of the 220 replicates differ in a few recovered assays; this moves four cells of Table `tab:supp_recon_synthetic` in the last digit and none of the values quoted in the text. The random forest and extra trees fits differ from those on macOS by up to about 0.001 in R². The settings that the weakly penalised Huber fits reach (static R² about −5) vary in the third decimal between runs; the canonical settings agree to 1e-5.
