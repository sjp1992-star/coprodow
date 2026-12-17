#!/usr/bin/env bash
# Build XGBoost 3.2.0 against LLVM libc++ (and libomp) on Linux x86-64, so that it makes the same random draws
# as the macOS (arm64) build that produced the paper's XGBoost results.
#
# XGBoost draws its row and column subsamples with C++ standard-library distributions
# (std::bernoulli_distribution, std::uniform_real_distribution, std::shuffle) on a std::mt19937 engine.
# The engine is standardised, the distributions are not: libstdc++ (the Linux wheels) and libc++ (macOS)
# turn the same engine output into different draws. Built against libc++, Linux makes the same draws as macOS.
#
# usage (from the package root):  bash environment/build_xgb_libcxx.sh [PYTHON] [TARGET]
#   PYTHON  the python of the installed environment (default: python3 on the PATH)
#   TARGET  where the importable package goes (default: ./xgb_libcxx)
# then run anything with   PYTHONPATH=TARGET PYTHON ...   Only xgboost is replaced; the environment itself is
# not modified. Build time about 2 minutes on 4 cores. Tested on Ubuntu 24.04 with clang, libc++ and libomp 18.
set -euo pipefail
PY="${1:-python3}"
T="$(mkdir -p "${2:-xgb_libcxx}" && cd "${2:-xgb_libcxx}" && pwd)"
SDIST_SHA256=99b0e9a2a64896cdaf509c5e46372d336c692406646d20f2af505003c0c5d70d

# 1) toolchain: clang, cmake, libc++, libc++abi, libomp (Ubuntu 24.04 package names below)
if ! echo '#include <random>' | clang++ -stdlib=libc++ -x c++ -fsyntax-only - 2>/dev/null; then
  if [ "$(id -u)" = "0" ] && command -v apt-get > /dev/null; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      clang cmake libc++-18-dev libc++abi-18-dev libomp-18-dev
  else
    echo "install clang, cmake and the libc++, libc++abi and libomp development packages first, e.g." >&2
    echo "  sudo apt-get install clang cmake libc++-18-dev libc++abi-18-dev libomp-18-dev" >&2
    exit 1
  fi
fi

# 2) the PyPI source distribution of exactly 3.2.0
W="$(mktemp -d)"
"$PY" -m pip download xgboost==3.2.0 --no-binary xgboost --no-deps -d "$W" -q
echo "$SDIST_SHA256  $W/xgboost-3.2.0.tar.gz" | sha256sum -c -
tar xzf "$W/xgboost-3.2.0.tar.gz" -C "$W"

# 3) CPU-only Release build with clang + libc++ + libomp
cd "$W/xgboost-3.2.0/cpp_src" && mkdir build && cd build
CC=clang CXX=clang++ cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-stdlib=libc++" \
  -DCMAKE_SHARED_LINKER_FLAGS="-stdlib=libc++ -lc++abi" \
  -DCMAKE_EXE_LINKER_FLAGS="-stdlib=libc++ -lc++abi" > "$W/cmake.log"
make -j"$(nproc)" > "$W/make.log"

# 4) importable package: the source distribution's python sources + the libc++ library
rm -rf "$T" && mkdir -p "$T"
cp -r "$W/xgboost-3.2.0/xgboost" "$T/xgboost"
mkdir -p "$T/xgboost/lib" && cp ../lib/libxgboost.so "$T/xgboost/lib/"
ldd "$T/xgboost/lib/libxgboost.so" | grep -E "c\+\+|omp"
PYTHONPATH="$T" "$PY" -c "import xgboost, xgboost.core as c; print('xgboost', xgboost.__version__, c._LIB._name)"
echo "built: use PYTHONPATH=$T"

# 5) check, from the package root (FCC data in place): two XGBoost cells of the paper (seed 42, 1% and 10% retention)
#    PYTHONPATH=$T $PY src/run_sparse_lab_sweep.py --bases XGBoost --seeds 42 --schedules random_uniform \
#        --retention-pcts 1 10 --D-hours 0 --out xgb_check.csv
#    $PY reproduce/compare_to_canonical.py --new xgb_check.csv \
#        --canonical results/sparse_lab/fcc_sparse_lab_classical.csv --subset
