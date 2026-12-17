#!/usr/bin/env python3
"""Pre-flight check for a reproduction run: interpreter, packages, data files.

    python3 reproduce/env_check.py            # everything
    python3 reproduce/env_check.py --no-torch # skip the deep-model stack

Exit 0 if every requirement for the selected stages is present.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]        # .../soft-sensor
BUNDLE = ROOT.parent

CORE = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "statsmodels", "xgboost"]
DEEP = ["torch"]
TUNING = ["optuna"]

# Release: the data files are found exactly as the runners find them (src/data_loaders.py:
# SOFTSENSOR_DOW_DIR / SOFTSENSOR_FCC_CSV, then data/ and cep-fcc-benchmark/ in the repository),
# and compared with the checksums of the files used in the paper (data/README.md).
SHA256 = {
    "ImpurityDataSet_Training_OutliersRemoved_fixed.csv": "4a6cb144e12643b9c8914d6115f168a3c6112810a692a8368a8dffed7d363579",
    "ImpurityDataset_Validation.csv": "12e65b3685dfc124557d7f53e8d6c339861cfb2fba20985ca75e6150e001300a",
    "fcc_normalized_data.csv": "0286a76884dbde3c75e77c562fbbe46d372abaa996c0809a5a1fd0d25785fcb1",
}


def data_files():
    sys.path.insert(0, str(ROOT / "src"))
    from data_loaders import DOW_DIR, FCC_CSV_CANDIDATES
    fcc = next((p for p in FCC_CSV_CANDIDATES if p.exists()), FCC_CSV_CANDIDATES[0])
    return [DOW_DIR / "ImpurityDataSet_Training_OutliersRemoved_fixed.csv",
            DOW_DIR / "ImpurityDataset_Validation.csv", fcc]


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pkgs(names: list[str], label: str) -> list[str]:
    missing = []
    for n in names:
        try:
            m = importlib.import_module(n)
            print(f"  [ok]      {n:14s} {getattr(m, '__version__', '?')}")
        except Exception as exc:                       # noqa: BLE001
            print(f"  [MISSING] {n:14s} ({type(exc).__name__})")
            missing.append(n)
    if missing:
        print(f"  -> {label} incomplete: pip install {' '.join(missing)}")
    return missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-torch", action="store_true", help="skip deep-model packages")
    ap.add_argument("--with-tuning", action="store_true", help="also require optuna")
    a = ap.parse_args()

    print(f"interpreter : {sys.executable}")
    print(f"python      : {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        print("  [FAIL] Python >= 3.9 required")
        return 1

    print("\ncore packages (stages 0, 1, 3-classical, 4):")
    missing = check_pkgs(CORE, "core stack")

    if not a.no_torch:
        print("\ndeep-model packages (stage 2, deep half of stage 3):")
        missing += check_pkgs(DEEP, "deep stack")
    if a.with_tuning:
        print("\nhyper-parameter search (optional, stage 2 re-tuning only):")
        missing += check_pkgs(TUNING, "tuning stack")

    print("\ndata files:")
    missing_data = []
    try:
        files = data_files()
    except Exception as exc:                       # noqa: BLE001
        print(f"  [FAIL]    cannot import src/data_loaders.py ({type(exc).__name__}: {exc})")
        return 1
    for p in files:
        if not p.exists():
            print(f"  [MISSING] {p}   (see data/README.md)")
            missing_data.append(p)
            continue
        same = sha256(p) == SHA256.get(p.name)
        print(f"  [ok]      {p}  ({p.stat().st_size/1e6:.1f} MB)"
              + ("" if same else "  WARNING: checksum differs from the file used in the paper"))

    print()
    if missing or missing_data:
        print("VERDICT: NOT READY")
        return 1
    print("VERDICT: READY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
