# Hyper-parameters: search spaces, budgets, validation segments and selected values

No hyper-parameter or correction parameter is chosen on a scored segment (the FCC test block or the
Dow validation assays). Configurations are JSON objects with the keyword names of the code;
`"max_depth": null` means unlimited depth. Base names are those of the code (`RandomForest` is
"Random forest" in the paper).

| File | Contents | Rows |
|---|---|---|
| `search_spaces.csv` | Every base on both processes: what is tuned and when (`tuned`), the tuned hyper-parameters, the search space, the selection method, the budget, the validation segment, the configuration used, and for the networks the training settings of the reported runs. | 36 |
| `selected_per_fit.csv` | The values chosen inside every reported fit, per process, base, retention level (Dow: 100, all training assays) and seed: the cross-validated hyper-parameters of Ridge, Lasso, ElasticNet, Huber and PLS (with the number of non-zero coefficients for Lasso and ElasticNet), whether HistGBDT's built-in early stopping was active and how many iterations it ran, and KSF-Net's fusion weight and number of kept inputs. `n_train_labels` is the number of training labels that survive the retention mask. | 189 |
| `dow_retune_search.csv` | Dow re-tuning check (robustness only; not used for the reported results): for 8 networks and 4 tree ensembles, the search space, budget (25 trials), objective, trial 1, the configuration used in the paper and its inner-CV R² (trees), and the best configuration and its inner-CV R². `best_trial` counts from 1 (trees only). | 12 |
| `hparam_manifest.json` | The configuration record the files above and the supplementary budget table are generated from: data splits, seeds, search spaces, budgets and validation segments, and the configurations used. | |

`python tools/make_package_tables.py .` (from the package root) writes the three CSV files. It reads the
network search spaces from the `suggest_*` calls in `src/` (`_bench_pytorch.py`, `tune_deep_fcc.py`,
`tune_deep_dow.py`) and the FCC random-forest and XGBoost spaces from `src/_bench_sklearn.py`; the values
selected inside the fits come from `results/hparams/selected_hparams_{fcc,dow}.csv`
(`tools/hparams/selected_hparams.py`).

The corrector's gain is chosen from {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95} by a 70/30
forward split of the out-of-fold base residuals, inside the training labels; the selected value of
every run is the `ema_alpha` column of the per-seed files in `results/per_seed/`.
