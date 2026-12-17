# Code package: Industrial Soft Sensors under Online Bias Correction and Sparse Laboratory Feedback

This package accompanies the paper of the same title, submitted to *Control Engineering Practice*. It holds the code, configurations and result files behind the tables and figures, the Dow assay-reconstruction manifest and the split and mask manifests. Neither dataset is included; `data/README.md` says where to obtain them and how to check them.

The study trains 18 base soft sensors (nine classical regressors, the hybrid KSF-Net, five deep time-series networks and three recurrent networks) on two processes and corrects each with the same training-calibrated exponential moving average (EMA) of the laboratory residuals:

* **Dow Data Challenge** (impurity at the outlet of a distillation train): the real, irregular laboratory cadence;
* **CEP-FCC-Benchmark** (bio-feedstock co-processing in a fluid catalytic cracking unit): feedback density varied by random masking from 50% to 1% of the labels. FCC times are nominal, counted in records of 10 min; the record has interruptions (`data/README.md`).

## Where each item is

| Item | Where |
|---|---|
| Assay-reconstruction manifest | `results/recon/manifest_release.csv`: one row per recovered Dow assay (time, feasible interval, split, flags; no assay values), with `manifest_summary.csv`, `recon_checks.csv` and `interval_anatomy.csv`. The scripts that regenerate them from the challenge files are in `recon/` (section "Dow assay times"). |
| Split manifests and FCC mask seeds | `configs/splits/fcc_split.csv` and `configs/splits/fcc_masks.csv` (every FCC mask: seed, retention level, number of kept labels and a checksum of their positions), `configs/masks_and_seeds.json`. The Dow split is the `split` column of the reconstruction manifest. |
| Preprocessing, correction and evaluation code | `src/` (see "Layout"), the staged pipeline in `reproduce/`, pinned environments in `environment/` |
| Supplementary sensitivity analyses | `reproduce/s3_robustness.sh` and its result files in `results/sparse_lab/`: return delay, decoupling of training and feedback density, ten masks, schedule shapes, spike retention, lag depth, variable selection |
| Configurations behind the tables and figures | `configs/`, and the generators named in "Reproduce" |
| Scripts behind every table and figure of the paper | `TABLES_AND_FIGURES.md` names the script that makes each table and figure and what it reads; the analyses added in the revision are in `analysis/`, the figure scripts in `figures/` |
| Search spaces, budgets and validation segments for every model | `configs/hparams/`; its `README.md` indexes the files |
| Dow re-tuning check | `results/per_seed/dow_retune_per_seed.csv` and `configs/hparams/dow_retune_search.csv`; the network search is `src/tune_deep_dow.py` (stage 2), the tree-ensemble scripts are in `tools/dow_tree_retune/` and their outputs in `results/dow_tree_retune/` |
| Per-seed results | `results/per_seed/`; its `README.md` gives the largest across-seed standard deviations |

## Layout

| Path | Contents |
|---|---|
| `src/` | data loading and preprocessing (`data_loaders.py`, `dow_events.py`), base models, the EMA corrector and the other correction rules (`arrc.py`), out-of-fold residuals (`oof_residuals.py`), the sparse-feedback harness (`sparse_lab.py`), experiment runners (`run_sparse_lab_*.py`), tuning scripts (`_bench_*.py`, `tune_deep_*.py`), table and number generators |
| `reproduce/` | the staged pipeline, `s0` (tests) to `s4` (numbers and tables) |
| `configs/` | hyper-parameters (`hparams/`), splits and masks (`splits/`, `masks_and_seeds.json`) |
| `results/` | the result files that the tables, figures and numbers are computed from |
| `recon/` | the Dow assay-time reconstruction: feasible intervals and manifest |
| `analysis/` | the analyses added in the revision, one folder each with a `README.md`, its scripts, the result tables behind the printed values, the expected outputs and a `verify.sh`: paired intervals (`statistics/`), the FCC persistence and per-base tables and the macros they feed (`revision_numbers/`), correction rules and feedback age (`correctors/`), laboratory turnaround and missingness (`delay/`), model updating under injected drift (`updating/`), uncertainty of the reconstructed Dow schedule (`recon_uncertainty/`); `fcc_interruptions/` holds the script behind panel C of Table S16, without expected outputs or `verify.sh` because its inputs are not in the package (see its README) |
| `figures/` | the scripts that draw the six figures of the paper and Figure S1 of the Supplementary Material, with the drawn numbers of each in `figures/expected/` |
| `TABLES_AND_FIGURES.md` | every table and figure, the script that makes it and what that script reads |
| `tools/` | `dow_xlsx_to_csv.py` (Dow input files from the organisers' workbooks), `split_manifest.py`, `make_package_tables.py` (per-seed and search-space files), `hparams/`, `dow_tree_retune/` |
| `tests/` | unit tests |
| `environment/` | pinned package versions (Linux x86-64 lock with hashes; macOS arm64 lock) |
| `data/README.md` | how to obtain the two datasets |
| `MANIFEST.sha256` | checksum of every file in the package |

## Names in the code and in the paper

| Code | Paper |
|---|---|
| `ema_adaptive` | the training-calibrated EMA, the method studied (its gain α̂ is selected on training residuals and then held fixed) |
| `ema` | EMA with a fixed gain |
| `qin_obl` | decreasing gain, K = 1/(n+1) (Qin et al., 2021) |
| `obl_constK_0.83`, `obl_constK_0.74` | constant-gain OBL with the gains deployed by Qin et al. (computed by the network runners only) |
| `mean_bias`, `naive`, `ar1`, `ar1_huber` | mean bias, last residual, AR(1), Huber AR(1) |
| `base_test_r2`, `arrc_r2`, `persistence_r2` | static R², corrected (deployed) R², persistence R² |
| `RandomForest` | Random forest |

Section and table numbers in code comments refer to the first submission where they differ.

## Install

Python 3.12. On Linux:

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r environment/requirements-lock-linux-x86_64-core.txt
pip install torch==2.13.0          # the networks only
```

On macOS (Apple silicon): `bash environment/setup_env_macos.sh`.

Most results of the paper were computed on macOS (arm64) with Python 3.12.7, NumPy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, SciPy 1.13.1, statsmodels 0.14.2, XGBoost 3.2.0 and PyTorch 2.13.0 (CPU); the lock files in `environment/` pin every package for macOS (arm64) and Linux (x86-64). XGBoost draws its row and column subsamples with C++ standard-library distributions, which differ between the Linux wheels and macOS, so on Linux the stock wheel gives slightly different XGBoost fits. `bash environment/build_xgb_libcxx.sh` builds the same XGBoost version against LLVM libc++ (about 2 minutes; the script lists the Ubuntu packages it needs); run with `PYTHONPATH=xgb_libcxx` and the Linux XGBoost fits make the same draws as on macOS.

## Data

See `data/README.md`. In short: put the FCC file at `cep-fcc-benchmark/fcc_normalized_data.csv`, and make the two Dow input files from the organisers' workbooks with `python tools/dow_xlsx_to_csv.py <folder with the workbooks>` (it writes them to `data/dow_data/` and checks that they are identical to the files used in the paper). `SOFTSENSOR_FCC_CSV` and `SOFTSENSOR_DOW_DIR` point the code at other locations. `python reproduce/env_check.py` checks the environment and the data.

## Reproduce

```
bash reproduce/run_all.sh            # all stages
SMOKE=1 bash reproduce/run_all.sh    # a few cells per stage, minutes
```

| Stage | What it produces | Time on the authors' machine |
|---|---|---|
| `s0_verify.sh` | unit tests, environment check | < 1 min |
| `s1_sweeps_classical.sh` | Dow (real cadence) and FCC (8 retention levels × 3 masks) results of the ten classical and hybrid bases | Dow 5 min, FCC 71 min |
| `s2_sweeps_deep.sh` | the same for the eight networks, and the Dow network re-tuning check | Dow 8 min, FCC 3.5 to 7 h |
| `s3_robustness.sh` | the sensitivity analyses listed above | about 10 h |
| `s4_paper_artifacts.sh` | `results/paper_numbers/` (the numbers quoted in the paper, as LaTeX macros) and supplementary tables | minutes |

The stages write to `results/repro/`, and `reproduce/compare_to_canonical.py` compares a rerun with the shipped files. To build the numbers from a rerun, copy its files over those in `results/sparse_lab/` first. Regenerating the numbers and tables from the shipped result files is exact. Refitting is deterministic: on the authors' machine the classical bases reproduce the shipped results to the last stored digit; other platforms and library builds can differ slightly (on Linux the random forest and extra trees fits differ from those on macOS by up to about 0.001 in R²; XGBoost, see "Install"; the networks, see `reproduce/s2_sweeps_deep.sh`).

The per-seed results, the search-space files and the split manifests are generated with:

```
python tools/make_package_tables.py .      # results/per_seed/, configs/hparams/*.csv and two supplementary tables
python tools/split_manifest.py             # configs/splits/ (needs the FCC data)
```

`tools/dow_tree_retune/README.md` explains how to rerun the Dow tree re-tuning check.

## Dow assay times

The Dow target column is a linear interpolation of irregular laboratory assays onto the hourly grid of the process data, rounded. `src/dow_events.py` recovers the assays from it, and one row of the Dow model matrices is one recovered assay. `recon/` documents how precisely the recovered times are identified:

```
python recon/intervals.py         # feasible time interval of every recovered assay
python recon/build_manifest.py    # the reconstruction manifest
python recon/recon_checks.py      # the numbers reported about the reconstruction, each with its definition
```

The manifest has one row per recovered assay: the recovered time, its feasible interval, the hourly input row the assay is paired with and whether that row is ambiguous within the interval, the recovery type, and the flags used in the paper (close pair, interval at relaxed bounds, suspect, in the model set). `manifest_summary.csv` gives the counts, `recon_checks.csv` each number with its definition, and `interval_anatomy.csv` the width of every interval and what makes a wide interval wide. The scripts write to `results/recon/intervals/` and `results/recon/manifest/`; two of the files there hold Dow assay values (`intervals_raw.csv` and `manifest_full.csv`) and must not be redistributed.
The four files in `results/recon/` are those used in the paper; the files regenerated in `results/recon/manifest/` should be identical to them.

## Evaluation protocol in brief

* **No look-ahead.** Inputs at time *t* use only process data up to *t*; a laboratory value corrects the model only after it has returned.
* **Chronological splits.** FCC: windows of 10 steps, 80/10/10 in time order; Dow: the challenge's training and validation files.
* **Masks.** On FCC, training labels survive with probability *p* ∈ {50, 30, 20, 10, 5, 3, 2, 1}%. Seed *s* ∈ {42, 52, 62} sets the training-label mask, *s* + 1000 the feedback mask on the test block and *s* + 2000 the networks' early-stopping labels on the validation block; seeds 72 to 132 are the seven additional masks of the ten-mask analyses.
* **Tuning and calibration** use the surviving training labels only: the linear bases are cross-validated with rolling-origin folds inside every fit, and the EMA gain is chosen from out-of-fold training residuals by a 70/30 forward split.
