# FCC predictions made across recording interruptions

The script behind panel C of Table S16 and the paragraph on it in Supplementary Section S6.

FCC times in the paper are nominal: the code counts time in records of 10 min (`data/README.md`). The FCC record is not contiguous, so a prediction can be made across an interruption of the record, with its newest returned value from before the interruption. `interruptions.py` scores the nine corrected classical bases against persistence (the nine-base value of Table S16, panel A, with the same bootstrap intervals) without these predictions, for interruptions longer than 1, 6 and 24 h, and with only the predictions made with no interruption since the newest returned value. Its docstring defines every case. It writes `fcc_interruptions.csv`; the copy used for the paper is `analysis/statistics/tables/fcc_interruptions.csv`, from which `analysis/statistics/make_statistics_tables.py` prints panel C.

| Path | Content |
|---|---|
| `interruptions.py` | The analysis (a few seconds). |

## Inputs

The script needs the time stamps of the FCC records. They are the data provider's original time stamps, which are not in the public data and are not distributed with this package. With them, put the 104,000 records in one CSV file, time in the first column and then the 16 columns of `fcc_normalized_data.csv` in the same order; the script checks, column by column after standardization, that the records are those of `fcc_normalized_data.csv`. The per-step predictions come from the ten-mask FCC run of `analysis/correctors/ext_classical.py` (`analysis/statistics/README.md`, "The runs").

```
python analysis/correctors/ext_classical.py fcc --seeds 42 52 62 72 82 92 102 112 122 132 --out WORK/out/fcc_classical_ext.csv --cache WORK/cache/fcc_classical
python analysis/fcc_interruptions/interruptions.py --fcc cep-fcc-benchmark/fcc_normalized_data.csv --dated DATED.csv --cache WORK/cache/fcc_classical --out OUT
```

`OUT/fcc_interruptions.csv` should equal `analysis/statistics/tables/fcc_interruptions.csv`. Its interval bounds can differ in the last digits between machines, because the linear-algebra library sums in a machine-dependent order. `OUT/fcc_interruptions_summary.csv` holds the other numbers that the paper takes from the time stamps (the docstring defines each): the 104,000 records span 1,104 days and the test block 220 days; the test block has 37 interruptions longer than 1 h, and the 11 longer than 24 h together last 139 days; at 1% retention, 7.5% of the scored steps are made across an interruption longer than 24 h, and these steps carry 37% of the squared error of persistence. This folder has no `expected/` or `verify.sh`, since its inputs are not in the package; `analysis/statistics/verify.sh` checks the printed panel against the shipped CSV.
