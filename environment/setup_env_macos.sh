#!/usr/bin/env bash
# Rebuild the paper's Python environment on macOS arm64 (Apple Silicon).
# Pins = softsensor_colab_bundle/requirements.txt (paper machine) + torch 2.13.0
# (the paper machine's torch). Usage:  bash setup_env_macos.sh <target_dir>
# Creates <target_dir>/pythons (CPython 3.12.7) and <target_dir>/venv312.
set -euo pipefail
T="${1:?usage: setup_env_macos.sh <target_dir>}"
mkdir -p "$T"
cd "$T"

# 1) uv bootstrap from the system python (any python3 >= 3.8 works)
[ -x uvboot/bin/uv ] || { /usr/bin/python3 -m venv uvboot && uvboot/bin/pip install -q uv; }
UV="$T/uvboot/bin/uv"
"$UV" --version

# 2) CPython 3.12.7 (the paper machine's interpreter version)
export UV_PYTHON_INSTALL_DIR="$T/pythons"
"$UV" python install 3.12.7
PY="$(ls -d "$T"/pythons/cpython-3.12.7-macos-aarch64-none)/bin/python3.12"

# 3) macOS AMFI kills the downloaded interpreter unless libpython is ad-hoc signed
codesign --force --sign - "$(dirname "$PY")/../lib/libpython3.12.dylib"
"$PY" -V

# 4) venv + exact pins
"$UV" venv --python "$PY" venv312
"$UV" pip install --python venv312/bin/python \
  numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.1 scipy==1.13.1 \
  matplotlib==3.9.2 statsmodels==0.14.2 xgboost==3.2.0 'pytest>=8' \
  torch==2.13.0

# 5) record what was installed
"$UV" pip freeze --python venv312/bin/python > requirements-lock-macos-arm64.txt
venv312/bin/python - <<'EOF'
import platform, sys, numpy, scipy, sklearn, pandas, statsmodels, xgboost, torch
print("python", sys.version.split()[0], platform.platform(), platform.machine())
for m in (numpy, scipy, sklearn, pandas, statsmodels, xgboost, torch):
    print(m.__name__, m.__version__)
print("torch threads", torch.get_num_threads(), "mps", torch.backends.mps.is_available())
EOF
echo ENV_OK
