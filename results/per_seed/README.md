# Per-seed results

Every value here is an R² (or a gain) computed from the result files of this repository. No
laboratory assay values are included.

- `static_r2`: the base model alone.
- `corrected_r2`: the deployed prediction, i.e. the base model with the training-calibrated EMA
  correction (mode `ema_adaptive` in the result files of `results/sparse_lab/`).
- `ema_alpha`: the gain selected for that run.
- `persistence_r2`: R² of persistence (the last returned assay) on the same scored points.
- Base names are those of the code; `RandomForest` is "Random forest" in the paper.

| File | Contents | Rows |
|---|---|---|
| `dow_per_seed.csv` | Dow, every base (9 classical, KSF-Net, 8 networks), seeds 42, 52 and 62, scored on the 628 validation assays. On Dow every assay is kept and fed back, so the seed sets model randomness only. | 54 |
| `fcc_per_seed.csv` | FCC, every base at every retention level (`retention_pct` 50, 30, 20, 10, 5, 3, 2, 1) and seed, scored on the test block. Seed *s* sets the training-label mask, *s*+1000 the feedback mask, *s*+2000 the mask on the networks' validation labels, and *s* all model randomness. | 432 |
| `dow_retune_per_seed.csv` | Dow re-tuning check: 8 networks and 4 tree ensembles, the configuration used in the paper (`used`) and the best of 25 Dow trials (`re-tuned`), per seed. `inner_cv_r2` is the search objective, the median R² over five contiguous blocks of the training assays (empty for the networks' used configuration, which was selected on FCC). | 72 |

The `used` rows of the tree ensembles in `dow_retune_per_seed.csv` were recomputed in the same run
as the re-tuned configurations. They agree with `dow_per_seed.csv` to within 0.0003 in R².

## Variation across seeds

Largest sample standard deviation (over the three seeds) of the corrected R²:

| | Classical | KSF-Net included | Networks |
|---|---|---|---|
| Dow | 0.007 (XGBoost) | 0.013 (KSF-Net) | 0.117 (DLinear) |
| FCC 50% | 0.002 | 0.002 | 0.002 |
| FCC 30% | 0.002 | 0.002 | 0.004 |
| FCC 20% | 0.003 | 0.003 | 0.005 |
| FCC 10% | 0.008 | 0.009 | 0.014 |
| FCC 5% | 0.011 | 0.011 | 0.020 |
| FCC 3% | 0.020 | 0.021 | 0.052 |
| FCC 2% | 0.020 | 0.024 | 0.033 |
| FCC 1% | 0.059 | 0.059 | 0.085 |

On FCC the seed also changes the label masks, so these spreads include the mask-to-mask variation.

## Regenerating

`python tools/make_package_tables.py . --sd-json sd.json` (from the package root) reads the result files
under `results/` and writes these files, the files in `configs/hparams/`, the two supplementary tables (to
`paper/tables/supp/`) and, in `sd.json`, the standard deviations above; `--help` lists the inputs.
