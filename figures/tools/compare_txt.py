#!/usr/bin/env python3
"""Compare the .txt that a figure script writes beside its figure with the copy in figures/expected/.

    python compare_txt.py <expected dir> <new dir> <name> [<name> ...]

Lines naming input files (with their SHA-256) and the tag line are skipped, since they hold local paths.  Two lines
of Figure 6 hold Dow values in impurity units (window RMSE, residual range); they are not in expected/ and are
skipped here too.  Every other line must be identical.  Exit code 1 on any difference.
"""
import sys
from pathlib import Path


def lines(path: Path) -> list:
    keep = []
    for line in path.read_text().splitlines():
        if "sha256" in line or line.startswith("tag:"):
            continue
        if "RMSE static" in line or "residuals " in line:
            continue
        keep.append(line.rstrip())
    return keep


def main() -> int:
    exp, new, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    bad = 0
    for name in names:
        a, b = lines(exp / f"{name}.txt"), lines(new / f"{name}.txt")
        if a == b:
            print(f"{name}: identical ({len(a)} lines)")
            continue
        bad += 1
        print(f"{name}: DIFFERS")
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"  first difference, line {i + 1}:\n    expected: {x}\n    new:      {y}")
                break
        else:
            print(f"  expected {len(a)} lines, new {len(b)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
