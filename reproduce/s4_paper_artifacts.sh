#!/usr/bin/env bash
# STAGE 4 -- turn result CSVs into the numbers, tables, figures and PDF.
#
# Everything here reads the CANONICAL CSVs under results/sparse_lab/. To
# drive it from a reproduction run instead, copy the files of results/repro/
# over them first (README.md, "Reproduce").
#
# Derived artefacts regenerated here (deterministic, safe to overwrite):
#   results/sparse_lab/recursion_gain_summary.csv   aggregate table
#   results/sparse_lab/model_statistics.json        Friedman / MWU / Spearman
#   results/sparse_lab/error_metrics.json           nRMSE + physical RMSE
#   results/paper_numbers/paper_numbers.{tex,json,md}   359 macros
#   paper/paper_numbers.tex                         macros the manuscript reads
#   paper/figures/*.pdf                             figures of the submitted version
#   paper/tables/supp/*.tex                         supplementary tables
# (paper/ is $CEP_PAPER_DIR, default paper/ in the repository)
source "$(dirname "$0")/_common.sh"

echo "############ STAGE 4: analysis, macros, figures, PDF"

step "s4 recursion gain summary" "$PY" -u src/analyze_recursion_gain.py
step "s4 model statistics"       "$PY" -u src/analyze_model_statistics.py
step "s4 error metrics"          "$PY" -u src/analyze_error_metrics.py
step "s4 paper numbers"          "$PY" -u src/build_paper_numbers.py
step "s4 invariants"             "$PY" -u src/check_paper_invariants.py
step "s4 figures"                "$PY" -u src/make_obl_figures.py
step "s4 supplement tables"      "$PY" -u src/build_supplement.py

PAPER="${CEP_PAPER_DIR:-$REPO/paper}"
if command -v latexmk >/dev/null 2>&1 && [ -f "$PAPER/main.tex" ]; then
  step "s4 latexmk main"       latexmk -pdf -interaction=nonstopmode -cd "$PAPER/main.tex"
  step "s4 latexmk supplement" latexmk -pdf -interaction=nonstopmode -cd "$PAPER/supplementary_material.tex"
else
  echo "    (latexmk not on PATH, or no main.tex in $PAPER -- skipping the PDF build)"
fi

echo ""
echo "--- diff of the macro snapshot (should be '0 changes' on a clean re-run) ---"
tail -3 "$REPO/results/paper_numbers/paper_numbers_diff.txt" 2>/dev/null
