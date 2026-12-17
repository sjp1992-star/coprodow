# Figures

The scripts that draw the six figures of the paper and Figure S1 of the Supplementary Material from the result files. Each script draws its figure at the printed size (the text width of the journal layout, 7.22 in; Figure 4 one column, 3.49 in) as PDF and PNG, checks that no text is smaller than 8 pt, and writes a `.txt` beside it with its inputs (SHA-256) and every number it draws. `src/figdata.py` computes the numbers with the definitions of `src/build_paper_numbers.py`, so a figure and the text value it illustrates are the same number.

| Figure | Script | Inputs besides `results/sparse_lab/` | Needs the Dow data |
|---|---|---|---|
| 1 Benchmark design | `src/fig_study_design.py` | `results/sparse_lab/feature_selection/fs_sweep.csv`, `results/sparse_lab/dow_fe_ablation.csv`, the FCC data (deployment masks), the Dow assay times (trace below) | yes |
| 2 Workflow of Algorithm 1 | `src/fig_workflow.py` | none | no |
| 3 Correction narrows the model spread | `src/fig_band_collapse.py` | none | no |
| 4 Variable selection per process | `src/fig_feature_value_v3b.py` | `analysis/statistics/tables/` (per-process effects), `analysis/statistics/expected/table_supp_fs_per_process.tex` (checked cell by cell) | no |
| 5 Feedback density | `src/fig_feedback_density_v2.py` | `figures/inputs/*_fullprec.csv`, `analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv`, `analysis/correctors/inputs/dow_thinning_18models.csv` | yes (assay times) |
| 6 Gain schedules | `src/fig_gain_schedules.py` | the trace below, `analysis/correctors/inputs/dow_18models_rules_persistence.csv`, `analysis/revision_numbers/expected/revision_numbers.json` | yes |
| S1 Error against feedback age | `src/fig_age_curves.py` | `analysis/correctors/tables/age_curves.csv` | no |

Commands, from the package root (`<out>` is any folder):

```
python figures/src/fig_workflow.py <out>
python figures/src/fig_band_collapse.py <out>
python figures/src/fig_feature_value_v3b.py <out>
python figures/src/fig_age_curves.py <out>

# with the Dow data (data/README.md) and the FCC data
python figures/src/make_dow_trace.py figures/private_inputs
python figures/src/fig_study_design.py <out>
python figures/src/fig_feedback_density_v2.py <out> \
    --fullprec-classical figures/inputs/fcc_sparse_lab_classical_fullprec.csv \
    --fullprec-repeats figures/inputs/fcc_mask_repeats_fullprec.csv --fullprec-csv analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv
python figures/src/fig_gain_schedules.py <out> --final
```

`make_dow_trace.py` recomputes the per-assay trace of the Dow HistGBDT cell with seed 42 (schedule regular, L = 1, D = 1) with the functions of `src/run_sparse_lab_dow.py`, and stops unless its static, corrected and persistence R² equal those of the result CSV. Figures 1 and 6 read it. The trace holds Dow assay values: it stays on your machine (`figures/private_inputs/` is in `.gitignore`).

Figure 5 uses full-precision values in two places: the FCC persistence line of (a) and the FCC reductions in mean squared error of (b). They come from a re-run of the classical bases with every value stored at 12 significant digits (`analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv`). `src/prep_fullprec_inputs.py` puts these values into copies of the two FCC classical result CSVs (`figures/inputs/`, with `MANIFEST.md`):

```
python figures/src/prep_fullprec_inputs.py <new folder> --fullprec analysis/revision_numbers/inputs/fcc_classical_ext_all10_10masks_fullprec.csv   # same two CSVs as figures/inputs/
```

Persistence depends only on the mask, so the full-precision values round to the 5-decimal ones of `results/sparse_lab/`. A few cells of three bases (KSF-Net, random forest, Huber) come from refits that are not bit-identical; `MANIFEST.md` counts them. Every other quantity of Figure 5 is read from `results/sparse_lab/`, so it equals Table 4 and the text.

## Check

```
PY=python bash figures/verify.sh
```

redraws the figures into a temporary folder and compares each `.txt` with `figures/expected/`. Lines naming input files are skipped. Two lines of Figure 6 give Dow values in impurity units (the RMSE in the window of panel (a) and the residual range of panel (d)); they are not in `expected/` and are skipped. Figures 1, 5 and 6 are drawn only when the Dow and FCC data are found. The printed figures were drawn with the package versions of `environment/` and the Liberation Sans font. With other fonts the pixels differ, but the numbers in the `.txt` files should not.
