# Paired comparisons: intervals against persistence and between bases, variable selection, decoupling

The scripts behind the 95% paired intervals of the paper and the tables built on them: in the main text, the bands with the degenerate fits in Table 1, the intervals and the best-minus-second row of Table 2, Table 3 (variable selection per process) and the intervals quoted in Sections 4.1 to 4.4; in the Supplementary Material, the variable-selection table with intervals (`tab:supp_fs_per_process`), the decoupling table (`tab:supp_decouple`), the paired effects against persistence and between bases (`tab:paired_effects`), the Dow rule table (`tab:supp_dow_rules`), the Dow paired table (`tab:supp_dow_paired`) and the interval marks of the per-base FCC table (`tab:supp_fcc_skill_base`, built in `analysis/revision_numbers/`).

| Path | Content |
|---|---|
| `bootstrap_lib.py` | The interval method: time blocks, circular block bootstrap with the same resampled blocks for every predictor, base and mask, replicate (mask or seed) weights, R² and MSE of a replicate from per-block sums. |
| `paired_effects.py` | Every base against persistence, the mean of the nine classical bases, best minus second and best minus worst, each base against the best, the classical-minus-deep gap, four consecutive test periods; per process and retention level. |
| `rules_dow_paired.py` | The Dow correction rules on HistGBDT (628 assays) against the training-calibrated EMA, with the same random stream as `paired_effects.py`. |
| `fs_replay.py` | Replays the variable-selection sweep (`results/sparse_lab/feature_selection/fs_sweep.csv`) cell by cell with the recorded feature subsets and keeps the per-step predictions. |
| `fs_effects.py` | Selector minus all features, per base and as the five-base mean, with intervals (Dow; FCC 1–10%). |
| `fs_cell_level.py` | The same at 20–50% FCC retention, at cell level without intervals. |
| `decouple_cells.py` | Rebuilds the decoupling cells (training at 50% with feedback swept; feedback at 50% with training swept) from the saved cells, without refitting a base model. |
| `decouple_effects.py` | The decoupling effects with intervals (`--seeds 42 52 62`: the three canonical masks of the table). |
| `bands.py` | Deployed bands with and without the bases whose static fit is degenerate, from `results/sparse_lab/`. |
| `interval_marks.py` | Marks the cells of the per-base FCC table whose interval contains zero. |
| `make_statistics_tables.py` | The six tables and `text_values.csv`, every number the text quotes from these files, as printed, with its definition. |
| `tables/` | The outputs of the scripts above for the runs used for the paper, in one folder as the scripts write them: R², differences of R², reductions in mean squared error, counts and interval ends only. `rules_dow_HistGBDT.csv` is shipped without its `rmse` column, which is in the units of the data. `fcc_interruptions.csv` (panel C of Table S16) is the output of `analysis/fcc_interruptions/interruptions.py`. |
| `inputs/fs_replay_fcc_dense.csv` | The replayed Ridge and ElasticNet cells at 20–50% FCC retention that `fs_cell_level.py` reads (R² only). |
| `expected/` | The outputs of `make_statistics_tables.py` as printed. |
| `verify.sh` | Rebuilds `expected/` from `tables/` into a temporary folder and compares the files byte for byte; recomputes `fs_effects_cell_level_fcc_dense.csv` from `fs_sweep.csv` and `inputs/`, and the two band tables from `results/sparse_lab/`. |

## Method

The test period is cut into blocks: 144 ten-minute records (about one nominal day) on FCC, 72 blocks, and one week of assay time on Dow, 35 blocks (a trailing partial block is merged into the last full one). A circular block bootstrap with blocks of three 144-record bins (FCC) or one week (Dow) draws the same blocks for every predictor, base and mask in a replicate, so every comparison is paired and keeps the shared test trajectory. In the two-stage design the masks (FCC) or seeds (Dow) are resampled with replacement as well. Each replicate's R² and mean squared error are computed exactly from per-block sums. 20,000 replicates, 95% percentile intervals, one random stream per retention level (seed 20261128 for `paired_effects.py` and `rules_dow_paired.py`, 20261129 for `fs_effects.py`, 20261130 for `decouple_effects.py`), so the runs are reproducible. The reduction in mean squared error relative to persistence is computed per base and mask and then averaged (`--skill-def mean_of_ratios`, the default); on Dow persistence is the same series for every base and seed, so the alternative definition gives the same values.

## Tables from the shipped results (seconds)

```
python analysis/statistics/make_statistics_tables.py --out <folder>
PY=python bash analysis/statistics/verify.sh
```

## The runs (need the data)

From the package root, with the Dow and FCC data in place (`data/README.md`). `WORK` and `OUT` are any local folders; the caches in `WORK` hold the target series, so keep them private. The per-step predictions come from the constant-gain extension runs of `analysis/correctors/` (see its README for run times):

```
python analysis/correctors/ext_classical.py dow --out WORK/out/dow_classical_ext.csv --cache WORK/cache/dow_classical
python analysis/correctors/ext_deep.py dow --recurrent-fcc-hparams --out WORK/out/dow_deep_ext.csv --cache WORK/cache/dow_deep
python analysis/correctors/ext_classical.py fcc --seeds 42 52 62 72 82 92 102 112 122 132 --out WORK/out/fcc_classical_ext.csv --cache WORK/cache/fcc_classical
python -c "import sys; sys.path.insert(0, 'src'); import numpy as np; from run_base_model_swap import load_dow; np.save('WORK/dow_t_val.npy', load_dow()['t_val'])"
```

Paired effects, Dow rules, interval marks and bands (about a minute):

```
python analysis/statistics/paired_effects.py --process dow --cache WORK/cache/dow_classical WORK/cache/dow_deep --y WORK/cache/dow_classical/dow_yte.npy --t WORK/dow_t_val.npy --out OUT
python analysis/statistics/paired_effects.py --process fcc --cache WORK/cache/fcc_classical --y WORK/cache/fcc_classical/fcc_yte.npy --out OUT
python analysis/statistics/rules_dow_paired.py --cache WORK/cache/dow_classical --y WORK/cache/dow_classical/dow_yte.npy --t WORK/dow_t_val.npy --out OUT
python analysis/statistics/interval_marks.py OUT analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv OUT
python analysis/statistics/bands.py --canon results/sparse_lab --out OUT
```

Variable selection (the replays take several hours):

```
B5="Ridge ElasticNet RandomForest XGBoost HistGBDT"
python analysis/statistics/fs_replay.py --fs-csv results/sparse_lab/feature_selection/fs_sweep.csv --dataset Dow --bases $B5 --cache WORK/fs_dow --out WORK/fs_dow.csv
python analysis/statistics/fs_replay.py --fs-csv results/sparse_lab/feature_selection/fs_sweep.csv --dataset FCC --bases $B5 --params 1 2 3 5 10 --cache WORK/fs_fcc --out WORK/fs_fcc.csv
python analysis/statistics/fs_replay.py --fs-csv results/sparse_lab/feature_selection/fs_sweep.csv --dataset FCC --bases Ridge ElasticNet --params 20 30 50 --cache WORK/fs_fcc_dense --out WORK/fs_fcc_dense_linear.csv
python analysis/statistics/fs_effects.py --process dow --cache WORK/fs_dow --t WORK/dow_t_val.npy --out OUT
python analysis/statistics/fs_effects.py --process fcc --cache WORK/fs_fcc --out OUT
python analysis/statistics/fs_cell_level.py --fs-csv results/sparse_lab/feature_selection/fs_sweep.csv --replay WORK/fs_fcc_dense_linear.csv --levels 20 30 50 --out OUT
```

Decoupling (about 6 minutes):

```
python analysis/statistics/decouple_cells.py --cache WORK/cache/fcc_classical --y WORK/cache/fcc_classical/fcc_yte.npy --out-cache WORK/dcache --out-csv WORK/decouple_cells.csv --bases Ridge ElasticNet Lasso Huber PLS RandomForest ExtraTrees XGBoost HistGBDT
python analysis/statistics/decouple_effects.py --cache WORK/cache/fcc_classical --dcache WORK/dcache --y WORK/cache/fcc_classical/fcc_yte.npy --seeds 42 52 62 --tag _m3 --out OUT
```

Then `python analysis/statistics/make_statistics_tables.py --tables OUT --out OUT/tables`. `OUT` also receives files that the paper does not use (each base against the best, block-length sensitivity, per-base FCC selection effects) and, from `rules_dow_paired.py`, an `rmse` column in the units of the data.

The per-step predictions behind `tables/` were computed on macOS (arm64). The variable-selection replays were run on Linux (x86-64) with XGBoost built against libc++, which makes the same random draws as on macOS (`environment/`); at 20–50% FCC retention the three tree ensembles are the cells of `fs_sweep.csv`. With these settings the runs give the shipped tables; other platforms and library builds can differ slightly (see the top-level README).
