#!/usr/bin/env bash
# Shared setup for every reproduce/ stage script.
# Sourced, not executed.

set -u -o pipefail

# Repo root = soft-sensor/ (this file lives in soft-sensor/reproduce/).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO="$(pwd)"

# Interpreter: override with PY=/path/to/python.
if [ -z "${PY:-}" ]; then
  if [ -x /opt/anaconda3/bin/python3 ]; then PY=/opt/anaconda3/bin/python3; else PY=python3; fi
fi

# All reproduction output lands here. Canonical CSVs under
# results/sparse_lab/ are NEVER written by these scripts.
OUT="${REPRO_OUT:-$REPO/results/repro}"
LOGDIR="$OUT/logs"
mkdir -p "$OUT/feature_selection" "$LOGDIR"

# Determinism / thread pinning, as used for the published runs.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TORCHDYNAMO_DISABLE=1
export PYTHONUNBUFFERED=1

# SMOKE=1 shrinks every grid to 1-2 cells so the whole pipeline can be
# exercised in minutes. Smoke output is NOT comparable to canonical.
SMOKE="${SMOKE:-0}"

CLASSICAL_BASES=(Ridge ElasticNet Lasso Huber PLS RandomForest ExtraTrees XGBoost HistGBDT KSF-Net)
FCC_CLASSICAL_9=(Ridge ElasticNet Lasso Huber PLS RandomForest ExtraTrees XGBoost HistGBDT)
DEEP_BASES=(DLinear TSMixer PatchTST Transformer iTransformer LSTM BiLSTM GRU)
SEEDS=(42 52 62)
RETENTIONS=(50 30 20 10 5 3 2 1)

if [ "$SMOKE" = "1" ]; then
  CLASSICAL_BASES=(Ridge HistGBDT)
  FCC_CLASSICAL_9=(Ridge HistGBDT)
  DEEP_BASES=(DLinear GRU)
  SEEDS=(42)
  RETENTIONS=(10)
fi

step() {  # step "<label>" <command...>
  local label="$1"; shift
  local log="$LOGDIR/$(echo "$label" | tr ' /' '__').log"
  echo ""
  echo "=== [$label] $(date '+%F %T') ==="
  echo "    log: $log"
  echo "    cmd: $*"
  if "$@" >>"$log" 2>&1; then
    echo "    -> ok ($(date '+%T'))"
  else
    echo "    -> FAILED, see $log"
    tail -15 "$log"
    return 1
  fi
}

cmp_canon() {  # cmp_canon <repro-file> <canonical-file> [tol]
  local new="$1" can="$2" tol="${3:-1e-9}" extra=()
  if [ ! -f "$can" ]; then echo "    (no canonical file at $can, skipping compare)"; return 0; fi
  # A smoke run only covers a couple of cells, so canonical-only rows are
  # expected rather than a failure.
  [ "$SMOKE" = "1" ] && extra=(--subset)
  "$PY" "$REPO/reproduce/compare_to_canonical.py" --new "$new" --canonical "$can" \
      --tol "$tol" "${extra[@]+"${extra[@]}"}" || true
}
