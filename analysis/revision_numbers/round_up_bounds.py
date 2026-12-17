#!/usr/bin/env python3
"""Print the two ten-mask constant-gain bounds of revision_numbers.tex as upper bounds.

The manuscript says that both constant gains stay "within" FccConstKMaxDiffMeanTen of
the training-calibrated EMA on FCC and that no single base differs by "more than"
FccConstKMaxDiffBaseTen. build_revision_numbers.py rounds these two maxima to the
nearest three-decimal value. This script replaces them in revision_numbers.tex by the
smallest three-decimal value at or above the full-precision maximum stored in
revision_numbers.json, and records the change in the JSON. It stops, without writing,
if a maximum lies within 1e-9 of a three-decimal step (rounding up would not be
stable), or if one of the two Dow bounds that the generator rounds to nearest
(DowConstKClassicalMaxGap, ConstKClassicalMaxGapBoth) is not also an upper bound.
Running it a second time changes nothing.

Run from the package root, after build_revision_numbers.py:
  python analysis/revision_numbers/round_up_bounds.py [OUT_DIR]
OUT_DIR is the generator's --out (default analysis/revision_numbers/out).
"""
import json
import math
import sys
from pathlib import Path

BOUNDS = {"FccConstKMaxDiffMeanTen": "maxdiff_mean_ten", "FccConstKMaxDiffBaseTen": "maxdiff_base_ten"}
NOTE = ("% FccConstKMaxDiffMeanTen and FccConstKMaxDiffBaseTen are upper bounds: rounded up to three "
        "decimals by round_up_bounds.py (full precision in revision_numbers.json).")


def ceil3(x):
    """Smallest three-decimal value at or above x; refuses x within 1e-9 of a three-decimal step."""
    if abs(x * 1000 - round(x * 1000)) <= 1e-6:
        raise SystemExit(f"{x!r} lies within 1e-9 of a three-decimal step; rounding up is not stable")
    return f"{math.ceil(x * 1000) / 1000:.3f}"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "analysis/revision_numbers/out")
    jpath, tpath = out / "revision_numbers.json", out / "revision_numbers.tex"
    J = json.loads(jpath.read_text())
    ck = J.get("constk")
    if not ck:
        raise SystemExit(f"{jpath}: no constant-gain values (the bound macros are TBD); nothing to round")
    lines = tpath.read_text().split("\n")

    record = {}
    for name, key in BOUNDS.items():
        x = ck[key]
        up, nearest = ceil3(x), f"{x:.3f}"
        head = r"\newcommand{\RevNum%s}{" % name
        where = [i for i, line in enumerate(lines) if line.startswith(head)]
        if len(where) != 1:
            raise SystemExit(f"{tpath}: {name} defined {len(where)} times")
        have = lines[where[0]][len(head):].rstrip("}")
        if have not in (nearest, up):
            raise SystemExit(f"{tpath}: {name} is {have}; expected {nearest} (generator) or {up}")
        lines[where[0]] = head + up + "}"
        J["macros"][name] = up
        record[name] = {"full_precision": x, "generator": nearest, "printed": up}

    dow = J["dow_constk_classical_maxabs"]
    for name, x in (("DowConstKClassicalMaxGap", dow), ("ConstKClassicalMaxGapBoth", max(dow, ck["maxdiff_base_ten"]))):
        if J["macros"][name] != ceil3(x):
            raise SystemExit(f"{name} = {J['macros'][name]} is not the three-decimal upper bound of {x!r}")

    if NOTE not in lines:
        lines.insert(next(i for i, line in enumerate(lines) if line.startswith(r"\providecommand{\RevNumTBD}")), NOTE)
    J["bounds_rounded_up"] = record
    tpath.write_text("\n".join(lines))
    jpath.write_text(json.dumps(J, indent=1))
    for name, r in record.items():
        print(f"{name:26s} {r['full_precision']:.6f}: generator {r['generator']}, printed {r['printed']}")


if __name__ == "__main__":
    main()
