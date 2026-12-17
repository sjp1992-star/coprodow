#!/usr/bin/env python3
"""Rebuild, byte for byte, the two Dow CSV files that src/data_loaders.py reads from the
organisers' Excel workbooks, and check them against the files used in the paper.

    python tools/dow_xlsx_to_csv.py <folder with the workbooks> [<output folder>]
    (default output folder: data/dow_data)

    ImpurityDataSet_Training_OutliersRemoved.xlsx -> ImpurityDataSet_Training_OutliersRemoved_fixed.csv
    ImpurityDataset_Validation.xlsx               -> ImpurityDataset_Validation.csv

Training workbook.  Its cell references are bare row numbers ("2" where "B2" is expected), which
openpyxl, and so pandas.read_excel, rejects; this is the "fix" in the file name.  Every row holds
all 46 cells in column order, so the cells are read in document order, and their text goes
through pandas.read_csv (default parser) and pandas.to_csv.  No row, column or timestamp changes.
The workbook writes its single-precision values as exact decimals of up to 20 digits; pandas'
default parser rounds some of them differently in the last bits of a double (relative
differences below 1e-12), and the file used in the paper was made this way.

Validation workbook.  A regular workbook: pandas.read_excel, then pandas.to_csv.  This needs
openpyxl, which the locked environment does not include (pip install openpyxl==3.1.5); it only
reads the workbook.

Both outputs are compared with the SHA-256 of the paper's files (data/README.md).  With the
pinned pandas (2.2.2) they are identical.
"""
from __future__ import annotations

import hashlib
import io
import re
import sys
import zipfile
from html import unescape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ("ImpurityDataSet_Training_OutliersRemoved.xlsx", "ImpurityDataSet_Training_OutliersRemoved_fixed.csv",
         "4a6cb144e12643b9c8914d6115f168a3c6112810a692a8368a8dffed7d363579")
VAL = ("ImpurityDataset_Validation.xlsx", "ImpurityDataset_Validation.csv",
       "12e65b3685dfc124557d7f53e8d6c339861cfb2fba20985ca75e6150e001300a")
N_COLS = 46


def training_csv(xlsx: Path) -> bytes:
    with zipfile.ZipFile(xlsx) as z:
        sheet = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
    lines = []
    for row in re.finditer(r"<row\b[^>]*>(.*?)</row>", sheet, flags=re.S):
        cells = []
        for c in re.finditer(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", row.group(1), flags=re.S):
            attrs, inner = c.group(1), c.group(2) or ""
            if 't="inlineStr"' in attrs:
                text = unescape(re.sub(r"<[^>]+>", "", inner))
            elif re.search(r'\bt="', attrs):
                raise SystemExit(f"{xlsx.name}: unexpected cell type in {attrs.strip()!r}")
            else:
                v = re.search(r"<v>(.*?)</v>", inner, flags=re.S)
                text = v.group(1) if v else ""
            if "," in text or '"' in text or "\n" in text:
                raise SystemExit(f"{xlsx.name}: cell text {text!r} would need CSV quoting")
            cells.append(text)
        if len(cells) != N_COLS:
            raise SystemExit(f"{xlsx.name}: a row has {len(cells)} cells, expected {N_COLS}")
        lines.append(",".join(cells))
    df = pd.read_csv(io.StringIO("\n".join(lines) + "\n"))
    return df.to_csv(index=False, lineterminator="\n").encode()


def validation_csv(xlsx: Path) -> bytes:
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        raise SystemExit("reading the validation workbook needs openpyxl: pip install openpyxl==3.1.5")
    return pd.read_excel(xlsx).to_csv(index=False, lineterminator="\n").encode()


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "dow_data"
    out.mkdir(parents=True, exist_ok=True)
    print(f"pandas {pd.__version__}")
    ok = True
    for (xlsx, csv, digest), make in ((TRAIN, training_csv), (VAL, validation_csv)):
        if not (src / xlsx).is_file():
            raise SystemExit(f"{src / xlsx} not found")
        data = make(src / xlsx)
        (out / csv).write_bytes(data)
        same = hashlib.sha256(data).hexdigest() == digest
        ok = ok and same
        print(f"  {'[ok]     ' if same else '[DIFFERS]'} {out / csv}  ({len(data):,} bytes)")
    if not ok:
        print("A file differs from the one used in the paper.  Check the workbooks against the SHA-256 in "
              "data/README.md and use the pinned pandas (2.2.2).")
        sys.exit(1)
    print("Both files are identical to the ones used in the paper.")


if __name__ == "__main__":
    main()
