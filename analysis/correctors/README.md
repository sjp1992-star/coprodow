# Correction rules: age-aware baselines, every rule by feedback gap, constant gains on every base

The scripts behind the supplementary tables on feedback thinning within Dow (`tab:supp_dow_thin`), the age-aware baselines (`tab:supp_age_rules`) and every correction rule by feedback gap (`tab:supp_rules_by_gap`); the Dow constant-gain values of the rule table of the main text (`tab:rule_robustness`, 0.777 and 0.784) and the comparisons over all eighteen Dow bases; the feedback-age results of the main text; and the inputs of the feedback-age figure and the Dow thinning curves drawn by `figures/`.

| Path | Content |
|---|---|
| `timestamped_correctors.py` | The age-aware and online-adaptive rules: mean-reverting persistence, time-stamped Kalman filters (Ornstein–Uhlenbeck and random-walk bias), the age-decayed EMA, online re-selection of α. Also imported by `analysis/delay/`. |
| `rules_cells.py` | Fits each cell of the study once (Dow: nine classical bases and KSF-Net, three seeds; FCC: the same bases, three masks, eight retention levels), exactly as the study's runners do, and caches what every rule needs. |
| `rules_check_cells.py` | Compares the cached cells with `results/sparse_lab/` (static base, persistence, training-calibrated EMA and its α̂). |
| `rules_eval.py` | Scores every rule on the cached cells with the same returned values, delays and scored steps: Dow at the native cadence, Dow with every *k*-th assay returned (`--dow-thin`), FCC at each retention level. |
| `rules_report.py` | Means over bases, paired differences and feedback-age curves with block-bootstrap intervals (one-week blocks on Dow, one-day blocks on FCC, 2000 draws): the files in `tables/`. |
| `rules_export_steps.py` | Writes the per-assay Dow predictions of every rule that `analysis/statistics/` uses for its paired Dow intervals. |
| `ext_common.py`, `ext_classical.py`, `ext_deep.py` | Constant-gain OBL (K = 0.83 and 0.74) next to the training-calibrated EMA, the decreasing gain and persistence on every base: classical bases and KSF-Net (Dow and FCC), the eight networks (Dow; needs PyTorch). |
| `dow_thinning_18.py` | Every *k*-th Dow assay returned, for all eighteen bases, from the caches of `ext_classical.py` and `ext_deep.py`: `inputs/dow_thinning_18models.csv`. |
| `reduce_dow_rules.py` | Per-base means over the three seeds of the Dow rows of `ext_classical.py` and `ext_deep.py`: `inputs/dow_18models_rules_persistence.csv`. |
| `make_correctors_tables.py` | The three tables (a CSV with one row per printed cell and the LaTeX tabular) and `text_values.csv`, every number the text quotes from these runs, with its definition. Reads `tables/`, `inputs/` and `results/recon/manifest_release.csv` (assay times, for the gaps of the thinning table). |
| `tables/` | `overall_by_rule.csv`, `paired_differences.csv`, `age_curves.csv`: the output of `rules_report.py` for the runs used for the paper. R², differences of R², relative changes in mean squared error and RMSE divided by the target standard deviation only. They also hold rules and base sets that the paper does not print. |
| `inputs/` | `dow_rules_by_cell.csv` (the Dow rows of `ext_classical.py` and `ext_deep.py` without the residual scales and RMSEs, which are in the units of the data), `dow_18models_rules_persistence.csv`, `dow_thinning_18models.csv`. R², reductions in mean squared error, α̂ and counts only. |
| `expected/` | The outputs of `make_correctors_tables.py`. The Supplementary Material prints the tables of the age-aware baselines and of every rule by feedback gap (Tables S20 and S21) with fewer rows. |
| `verify.sh` | Rebuilds `expected/` from `tables/` and `inputs/` into a temporary folder and compares the files byte for byte; recomputes `inputs/dow_18models_rules_persistence.csv` from `inputs/dow_rules_by_cell.csv` (equal to within 1e-12; the means are summed in a different order). |

## Tables from the shipped results (seconds)

```
python analysis/correctors/make_correctors_tables.py --out <folder>
PY=python bash analysis/correctors/verify.sh
```

## The runs (hours; need the data)

From the package root, with the Dow and FCC data in place (`data/README.md`). `CACHE` and `WORK` are any local folders; they hold the target series, so keep them private. The runs skip cells that are already done; `rules_cells.py` and `rules_eval.py` stop after `--max-minutes` (default 110), and running the same command again continues where it stopped.

Age-aware baselines and every rule by feedback gap:

```
python analysis/correctors/rules_cells.py dow --cache CACHE            # 30 cells, about 8 minutes
python analysis/correctors/rules_cells.py fcc --cache CACHE            # 240 cells, about 3 hours
python analysis/correctors/rules_check_cells.py --cache CACHE
python analysis/correctors/rules_eval.py dow --cache CACHE --out OUT
python analysis/correctors/rules_eval.py dow --dow-thin --cache CACHE --out OUT
python analysis/correctors/rules_eval.py fcc --cache CACHE --out OUT   # about 25 minutes
python analysis/correctors/rules_report.py --out OUT --B 2000          # OUT/tables/*.csv = tables/
python analysis/correctors/rules_export_steps.py --cache CACHE --out OUT/dow_steps
```

`rules_eval.py` writes one row per cell and rule (`OUT/rows_*.csv`) and the squared errors by time block and feedback-age bin (`OUT/agebins_*/`), which `rules_report.py` reads; both are in the units of the data. The bootstrap is seeded, so the report is reproducible.

Constant gains on every base (Dow) and Dow thinning for all eighteen bases:

```
python analysis/correctors/ext_classical.py dow --out WORK/out/dow_classical_ext.csv --cache WORK/cache/dow_classical
python analysis/correctors/ext_deep.py dow --recurrent-fcc-hparams --out WORK/out/dow_deep_ext.csv --cache WORK/cache/dow_deep
python analysis/correctors/dow_thinning_18.py WORK src                 # WORK/out/dow_thinning_18models.csv
python analysis/correctors/reduce_dow_rules.py --cells WORK/out/dow_classical_ext.csv WORK/out/dow_deep_ext.csv --out WORK/out
```

`--recurrent-fcc-hparams` gives LSTM, BiLSTM and GRU the configurations selected on dense FCC (`results/sparse_lab/tuned/fcc_deep_hparams.json`), the protocol of the paper; it leaves the other networks unchanged. The caches of these runs hold the per-step predictions that `analysis/statistics/` resamples.

On FCC, `ext_classical.py fcc --seeds 42 52 62 72 82 92 102 112 122 132` gives the ten-mask results that `analysis/revision_numbers/` reads; its input file holds the same rows with every value at 12 significant digits, recomputed from the cached predictions of each cell with the same operators.

The runs are deterministic. Other platforms and library builds can differ slightly (see the top-level README).
