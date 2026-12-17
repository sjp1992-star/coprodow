#!/usr/bin/env python3
"""Split and mask manifest of the FCC experiments.

    python tools/split_manifest.py [OUT_DIR]          (default: configs/splits)

Needs the FCC data file (data/README.md).  Writes two files:

fcc_split.csv   the chronological split of the windowed FCC series (windows of 10 steps, 80/10/10 in time
                order, src/data_loaders.load_fcc_data): for the training, validation and test blocks, the first
                and last window, the number of windows, and the rows of fcc_normalized_data.csv whose target
                the first and last window predict (window i ends at row i + 9, 0-based).

fcc_masks.csv   the random retention masks behind the FCC results.  For every mask seed s and retention level:
                the training-label mask (seed s, training block), the feedback mask (seed s + 1000, test
                block) and, for the three seeds shared by all bases, the networks' early-stopping mask
                (seed s + 2000, validation block).  Each row gives the number of kept labels and the SHA-256 of
                their indices (0-based within the block, written as decimal numbers joined by commas).
                Seeds 42, 52 and 62 are shared by all bases; seeds 72 to 132 are the seven additional masks of
                the ten-mask analyses (classical bases only).

The masks are functions of time only: src/sparse_lab.make_lab_schedule(n, 0, "random_uniform", seed=..., p=r/100),
called as src/run_sparse_lab_sweep.build_masks and src/run_sparse_lab_deep.build_val_mask call it; they never
see a target value.  The schedule-shape check (regular, jittered, block and Dow-matched schedules) uses the same
function through build_masks.  The Dow split is the challenge's two files; results/recon/manifest_release.csv lists
every recovered Dow assay with its split and whether it is in the model set.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import sparse_lab as sl                       # noqa: E402  (src/ on the path first)
from data_loaders import load_fcc_data        # noqa: E402

WINDOW = 10
RETENTION_PCT = [50, 30, 20, 10, 5, 3, 2, 1]
SHARED_SEEDS = [42, 52, 62]
EXTRA_SEEDS = [72, 82, 92, 102, 112, 122, 132]


def kept_hash(mask: np.ndarray) -> str:
    idx = np.flatnonzero(mask)
    return hashlib.sha256(",".join(str(int(i)) for i in idx).encode()).hexdigest()


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "configs" / "splits"
    out.mkdir(parents=True, exist_ok=True)
    X_tr, X_va, X_te, *_ = load_fcc_data(window_size=WINDOW)
    n = {"training": len(X_tr), "validation": len(X_va), "test": len(X_te)}

    rows, start = [], 0
    for seg in ("training", "validation", "test"):
        first, last = start, start + n[seg] - 1
        rows.append(dict(block=seg, first_window=first, last_window=last, n_windows=n[seg],
                         first_target_row=first + WINDOW - 1, last_target_row=last + WINDOW - 1))
        start += n[seg]
    pd.DataFrame(rows).to_csv(out / "fcc_split.csv", index=False)

    rows = []
    for family, seeds in (("shared", SHARED_SEEDS), ("ten-mask analyses", EXTRA_SEEDS)):
        for s in seeds:
            for r in RETENTION_PCT:
                masks = [("training labels", "training", s), ("feedback", "test", s + 1000)]
                if family == "shared":
                    masks.append(("network early stopping", "validation", s + 2000))
                for what, block, seed in masks:
                    m = sl.make_lab_schedule(n[block], 0, "random_uniform", seed=seed, p=r / 100.0)
                    rows.append(dict(seeds=family, mask_seed=s, retention_pct=r, mask=what, block=block,
                                     generator_seed=seed, n_rows=n[block], n_kept=int(m.sum()),
                                     kept_fraction=round(float(m.mean()), 6), sha256_kept_indices=kept_hash(m)))
    pd.DataFrame(rows).to_csv(out / "fcc_masks.csv", index=False)
    print(f"wrote {out}/fcc_split.csv ({n}) and fcc_masks.csv ({len(rows)} masks)")


if __name__ == "__main__":
    main()
