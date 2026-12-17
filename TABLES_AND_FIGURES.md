# Tables and figures

Every table and figure of the revised manuscript and its Supplementary Material, the script that makes it and what that script reads. Numbering as in the revised manuscript. `analysis/<group>/README.md` and `figures/README.md` give the commands; each of those folders has a `verify.sh` that rebuilds its tables or figures from the shipped files and compares them with `expected/`.

Most numbers quoted in the text come from the same scripts: the macros in `results/paper_numbers/paper_numbers.tex` (`src/build_paper_numbers.py`), the macros in `analysis/revision_numbers/expected/revision_numbers.tex`, the `expected/text_values.csv` of each analysis group (each number as printed, with its definition) and, for the Dow reconstruction, `results/recon/recon_checks.csv`. The others are settings of the study, values quoted from the cited literature, or simple summaries of the data.

## Main text

| Item | Made by | Reads |
|---|---|---|
| Figure 1 | `figures/src/fig_study_design.py` | `results/sparse_lab/`, the FCC data, the Dow assay times (`figures/src/make_dow_trace.py`, needs the Dow data) |
| Figure 2 | `figures/src/fig_workflow.py` | nothing |
| Figure 3 | `figures/src/fig_band_collapse.py` | `results/sparse_lab/` |
| Table 1 | `src/build_paper_numbers.py`; the rows with the degenerate fits: `analysis/statistics/bands.py`; FCC persistence: `analysis/revision_numbers/build_revision_numbers.py` | `results/sparse_lab/`, `figures/inputs/` |
| Table 2 | `src/build_paper_numbers.py`; the intervals: `analysis/statistics/paired_effects.py` | `results/sparse_lab/`; per-step predictions of `analysis/correctors/ext_classical.py` and `ext_deep.py` (need the data) |
| Figure 4 | `figures/src/fig_feature_value_v3b.py` | `analysis/statistics/tables/`, `results/sparse_lab/` (mean gaps) |
| Table 3 | `analysis/statistics/make_statistics_tables.py` | `analysis/statistics/tables/` (`fs_replay.py`, `fs_effects.py`, `fs_cell_level.py`) |
| Table 4 | `src/build_paper_numbers.py` | `results/sparse_lab/` |
| Figure 5 | `figures/src/fig_feedback_density_v2.py` | `results/sparse_lab/`, `figures/inputs/`, `analysis/revision_numbers/inputs/`, `analysis/correctors/inputs/`, the Dow assay times |
| Figure 6 | `figures/src/fig_gain_schedules.py --final` | `results/sparse_lab/`, `analysis/correctors/inputs/`, `analysis/revision_numbers/expected/revision_numbers.json`, the Dow trace (`figures/src/make_dow_trace.py`, needs the Dow data) |
| Table 5 | `src/build_paper_numbers.py`; constant gains and persistence: `analysis/revision_numbers/build_revision_numbers.py` (FCC) and `analysis/correctors/reduce_dow_rules.py` (Dow) | `results/sparse_lab/`, `analysis/revision_numbers/inputs/`, `analysis/correctors/inputs/` |

## Supplementary Material

| Item | Made by | Reads |
|---|---|---|
| Table S1 | `src/build_supplement.py` | `results/sparse_lab/` |
| Table S2 | `src/build_supplement.py` | `results/sparse_lab/` |
| Table S3 | `src/build_paper_numbers.py` (the run: `src/run_fe_ablation_dow.py`) | `results/sparse_lab/dow_fe_ablation.csv` |
| Table S4 | `analysis/statistics/make_statistics_tables.py` | `analysis/statistics/tables/` (`fs_replay.py`, `fs_effects.py`, `fs_cell_level.py`) |
| Table S5 | `src/build_supplement.py` | `results/sparse_lab/feature_selection/` |
| Table S6 | `src/build_supplement.py` | `results/sparse_lab/` |
| Table S7 | `src/build_supplement.py` | `results/sparse_lab/` |
| Tables S8–S11 | `analysis/delay/make_delay_tables.py` | `analysis/delay/inputs/` (`analysis/delay/delay_sim/`, `reduce_sweep.py`), `results/recon/manifest_release.csv` |
| Table S12 | `analysis/statistics/make_statistics_tables.py` (`decouple_cells.py`, `decouple_effects.py`); `src/build_supplement.py` writes the same table | `analysis/statistics/tables/`, `results/sparse_lab/` |
| Table S13 | `src/build_supplement.py` | `results/sparse_lab/` |
| Table S14 | `analysis/revision_numbers/build_revision_numbers.py` | `figures/inputs/`, `analysis/revision_numbers/inputs/` |
| Table S15 | `analysis/revision_numbers/build_revision_numbers.py`, then `add_interval_marks.py` | `figures/inputs/`, `analysis/statistics/tables/fcc_skill_interval_marks.csv` (`analysis/statistics/interval_marks.py`) |
| Table S16 | `analysis/statistics/make_statistics_tables.py` | `analysis/statistics/tables/` (`paired_effects.py`; panel C: `fcc_interruptions.csv`, from `analysis/fcc_interruptions/interruptions.py`) |
| Table S17 | `analysis/statistics/make_statistics_tables.py` | `analysis/statistics/tables/rules_dow_HistGBDT.csv` (`rules_dow_paired.py`) |
| Table S18 | `analysis/statistics/make_statistics_tables.py` | `analysis/statistics/tables/` (`paired_effects.py`) |
| Table S19 | `analysis/correctors/make_correctors_tables.py` | `analysis/correctors/inputs/dow_thinning_18models.csv` (`dow_thinning_18.py`), `results/recon/manifest_release.csv` |
| Figure S1 | `figures/src/fig_age_curves.py` | `analysis/correctors/tables/age_curves.csv` (`analysis/correctors/rules_report.py`) |
| Tables S20, S21 | `analysis/correctors/make_correctors_tables.py` | `analysis/correctors/tables/` (`rules_cells.py`, `rules_eval.py`, `rules_report.py`) |
| Table S22 | `tools/make_package_tables.py` | `configs/hparams/` |
| Table S23 | `tools/make_package_tables.py` | `results/per_seed/dow_retune_per_seed.csv`, `results/dow_tree_retune/` |
| Tables S24–S26 | `analysis/updating/make_updating_tables.py` | `analysis/updating/tables/` (`analysis/updating/run_cells.sh`) |
| Tables S27–S29 | `analysis/recon_uncertainty/make_recon_tables.py` | `analysis/recon_uncertainty/tables/` (`analysis/recon_uncertainty/run_all.sh`) |
| Figure S2 | `analysis/recon_uncertainty/suspects_evidence.py` | the Dow data, the feasible intervals of `recon/intervals.py` |

The Supplementary Material prints Tables S8–S11, S20, S21, S25 and S26 with fewer rows or columns than the scripts write. The `expected/` folders hold the full tables.

The tables of `analysis/` are rebuilt from the shipped files without the data. The data (`data/README.md`) are needed by `src/build_paper_numbers.py` and `src/build_supplement.py` (a few Dow quantities such as the evaluation-target scale), by Figures 1, 5 and 6 and Figure S2, and by the runs behind the result files.
