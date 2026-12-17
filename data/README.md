# Data

Neither dataset is included in this package.

## CEP-FCC-Benchmark (FCC)

Public, MIT licence: <https://github.com/Liangcao2018/CEP-FCC-Benchmark>.

Place `fcc_normalized_data.csv` at `cep-fcc-benchmark/fcc_normalized_data.csv` (relative to the package root), or set `SOFTSENSOR_FCC_CSV=/path/to/fcc_normalized_data.csv`.

The file used in the paper:

| File | Bytes | SHA-256 |
|---|---|---|
| `fcc_normalized_data.csv` | 32,774,783 | `0286a76884dbde3c75e77c562fbbe46d372abaa996c0809a5a1fd0d25785fcb1` |

The file holds 104,000 records at 10-minute intervals. The record is not contiguous, mainly because of planned turnarounds, maintenance shutdowns and quality-control filtering. FCC times in the paper and in this package are therefore nominal, counted in records of 10 min (144 records make one nominal day). `analysis/fcc_interruptions/` gives the FCC results without the predictions made across an interruption (Table S16, panel C).

## Dow Data Challenge (Dow)

The organisers of the Dow Data Challenge provide the data on request (Braun et al., *IFAC World Congress*, 2020; Qin et al., *Computers & Chemical Engineering* 153, 107451, 2021). The challenge page, <https://dschemaiandstats.github.io/dowdatasciencechallenge.html>, explains how to ask for access. The authors received the data from Dr Leo Chiang (Dow). They are not redistributed here.

The loader (`src/data_loaders.py`) reads two CSV files made from the challenge's workbooks. `tools/dow_xlsx_to_csv.py` makes them and checks that they are byte-identical to the files used in the paper:

```
pip install openpyxl==3.1.5                     # reads the validation workbook; used for nothing else
python tools/dow_xlsx_to_csv.py /path/to/workbooks   # writes data/dow_data/ (or give an output folder)
```

To keep the files elsewhere, set `SOFTSENSOR_DOW_DIR=/path/to/dir`.

| File read by the loader | Made from | Bytes | SHA-256 |
|---|---|---|---|
| `ImpurityDataSet_Training_OutliersRemoved_fixed.csv` (training) | `ImpurityDataSet_Training_OutliersRemoved.xlsx` | 8,539,046 | `4a6cb144e12643b9c8914d6115f168a3c6112810a692a8368a8dffed7d363579` |
| `ImpurityDataset_Validation.csv` (validation, the scored set) | `ImpurityDataset_Validation.xlsx` | 2,257,274 | `12e65b3685dfc124557d7f53e8d6c339861cfb2fba20985ca75e6150e001300a` |

The conversion adds, drops or edits no row, column or timestamp. The challenge's outlier-removed training workbook writes its cell references as bare row numbers, which pandas cannot read (the `_fixed` in the file name). It is the raw training series (`ImpurityDataset_Traning.xlsx`) without 515 of its 10,703 hourly rows (`results/dow_cleaning_audit/dropped_segments.csv`), stored in single precision: every remaining value equals the raw value rounded to single precision. The CSV holds these values as pandas' default parser reads the workbook's 20-digit decimals, within 1e-12 (relative) of the correctly rounded doubles, so use the script rather than another converter.

The workbooks used in the paper:

| File | Bytes | SHA-256 |
|---|---|---|
| `ImpurityDataSet_Training_OutliersRemoved.xlsx` | 3,963,264 | `41a09c685ccf60ce4ee068d78102151a705501a04f1d84d95a7214b55ffff2e1` |
| `ImpurityDataset_Validation.xlsx` | 2,496,261 | `2ecc3a228f19ca9ea32e3e88e599434053c2b48a0433ee2e13d576223bb08887` |
| `ImpurityDataset_Traning.xlsx` (raw training series; not read by any script in this package) | 4,472,194 | `33c6d2da201658bef89d4c984006bac1c054257dd182f065757f6a2d72ca088b` |

`ImpurityDataSet_Training_OutliersRemoved_fixed.xlsx` (4,845,884 bytes, SHA-256 `b62eaa86d8bcd3052e954b692e571ce75b3195535ec7a7303afb1bca48178006`), a copy of the training workbook with standard cell references, is not read by any script either.

The assay times recovered from the Dow target column, and their uncertainty, are documented in `recon/` (main README, "Dow assay times").
