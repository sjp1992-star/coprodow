# Revision numbers

The scripts that compute the numbers the revised manuscript prints through the `\RevNum...` macros, and two supplementary tables: "FCC persistence and correction rules versus label retention" (`tab:supp_fcc_persistence`) and "Reduction in mean squared error of each corrected classical base relative to persistence" (`tab:supp_fcc_skill_base`).

| File | Content |
|---|---|
| `dow_retune_summary.py` | Summary of the Dow re-tuning check of the eight networks (the configuration used in the paper against the best of 25 Dow trials), read from `results/per_seed/dow_retune_per_seed.csv`. R² values only. |
| `build_revision_numbers.py` | Computes the macros and writes `revision_numbers.tex`, the two tables and `revision_numbers.json` (every value at full precision). |
| `round_up_bounds.py` | Prints the two ten-mask constant-gain bounds (`FccConstKMaxDiffMeanTen`, `FccConstKMaxDiffBaseTen`) as upper bounds: the text says the gains stay "within" them. |
| `add_interval_marks.py` | Marks the cells of `tab:supp_fcc_skill_base` whose 95% paired interval includes zero, from `analysis/statistics/tables/fcc_skill_interval_marks.csv` (written by `analysis/statistics/interval_marks.py`), and adds the sentence that explains the mark to the caption. |
| `inputs/fcc_classical_ext_all10_10masks_fullprec.csv` | Per-cell FCC results of a re-fit of the nine classical bases and KSF-Net on the ten masks with the two constant-gain rules (`obl_constK_0.83`, `obl_constK_0.74`) added, every value stored at 12 significant digits. |
| `expected/` | The five output files as printed in the manuscript. |
| `verify.sh` | Regenerates the five files into a temporary folder and compares them byte for byte with `expected/`. |

## Commands

From the package root (seconds on a laptop):

```
python analysis/revision_numbers/dow_retune_summary.py
python analysis/revision_numbers/build_revision_numbers.py
python analysis/revision_numbers/round_up_bounds.py
python analysis/revision_numbers/add_interval_marks.py
```

They write to `analysis/revision_numbers/out/`. The defaults read:

- `figures/inputs/fcc_sparse_lab_classical_fullprec.csv` and `figures/inputs/fcc_mask_repeats_fullprec.csv`: the FCC result files of `results/sparse_lab/` (masks 42/52/62 and 72–132) with the persistence R² and the mean squared errors at full precision, taken from the re-fit file above by `figures/src/prep_fullprec_inputs.py` (see `figures/README.md` and `figures/inputs/MANIFEST.md`). With the five-decimal files (`--fcc-classical results/sparse_lab/fcc_sparse_lab_classical.csv --fcc-repeats results/sparse_lab/fcc_mask_repeats.csv`) every macro is the same and a few cells of the two tables differ in the last printed digit.
- `inputs/fcc_classical_ext_all10_10masks_fullprec.csv` for the constant-gain values. They are used only if the re-fit reproduces the training-calibrated EMA cells of the result files for every base (the `platform check` lines of the output); otherwise those macros are left as TBD.
- `analysis/correctors/inputs/dow_18models_rules_persistence.csv`: Dow R² of every base with the training-calibrated EMA and the two constant gains (means of three seeds, 628 scored assays).
- `results/paper_numbers/paper_numbers.tex`: two `\PaperNum` values for the gap between the rule tables (`RuleQinGapDow`, `RuleQinGapFcc`).
- `analysis/revision_numbers/out/dow_retune_summary.json`, written by the first command.
- `analysis/statistics/tables/fcc_skill_interval_marks.csv` for the interval marks (the last command).

## Check

```
PY=python bash analysis/revision_numbers/verify.sh
```

prints `identical` for each of the five files and exits with 0 when all match.
