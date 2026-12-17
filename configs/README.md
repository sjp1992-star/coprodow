# Configurations

* `hparams/`: for every base model and process, what is tuned and how (search space, budget, selection, validation segment), the configuration used, and the values selected inside every reported fit. `hparams/README.md` indexes the files. `hparams/hparam_manifest.json` is the configuration record the CSV files and the supplementary budget table are generated from (`tools/make_package_tables.py`, which also reads the network search spaces from the `suggest_*` calls in `src/`).
* `splits/fcc_split.csv`, `splits/fcc_masks.csv`: the chronological FCC split and every FCC retention mask, with a checksum of the kept positions (`tools/split_manifest.py`).
* `masks_and_seeds.json`: split sizes, mask rules and seeds in brief.

The network configurations themselves are in the runners (`TUNED` in `src/run_sparse_lab_deep.py` and `src/run_sparse_lab_dow_deep.py`, transcribed from the FCC search records in `results/fair_benchmark/`, which also hold the FCC random-forest and XGBoost configurations) and in `results/sparse_lab/tuned/fcc_deep_hparams.json` (recurrent networks); the configurations of the Dow network re-tuning check are in `results/sparse_lab/_rebaseline_2026-07-10/tuned_dow_deep_hparams.json`, and those of the Dow tree re-tuning check in `results/dow_tree_retune/search/`.
