#!/usr/bin/env bash
# STAGE 0 -- verification only, no sweeps. ~2 minutes, no torch needed.
#
# Recomputes every number in the manuscript from the canonical CSVs that
# ship with the repository, and checks them against the invariants. This
# is the stage to run first: it shows that the paper's numbers follow
# from the released result files, without re-running any experiment.
source "$(dirname "$0")/_common.sh"

echo "############ STAGE 0: verify the paper against the released CSVs"

step "s0 pytest"              "$PY" -m pytest tests/ -q
step "s0 paper numbers"       "$PY" src/build_paper_numbers.py
step "s0 invariants"          "$PY" src/check_paper_invariants.py
step "s0 supplement tables"   "$PY" src/build_supplement.py
step "s0 comparator selftest" "$PY" reproduce/compare_to_canonical.py --self-test

echo ""
echo "--- headline outputs ---"
tail -6 "$LOGDIR/s0_paper_numbers.log"
tail -6 "$LOGDIR/s0_invariants.log"
echo ""
echo "Expected: 49 tests pass (the network-protocol tests are skipped without torch);"
echo "359 / 359 numbers, 0 errors, 3 probes PASS; invariants OVERALL PASS; supplement 20/20 probes."
