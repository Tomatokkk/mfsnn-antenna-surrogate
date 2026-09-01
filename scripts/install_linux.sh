#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if command -v python3.9 >/dev/null 2>&1; then
  PYTHON_BIN="python3.9"
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; raise SystemExit(sys.version_info < (3, 9))'; then
  PYTHON_BIN="python3"
else
  echo "Python 3 is not installed. On CentOS Stream 8 run: sudo dnf install -y python39 python39-pip"
  exit 1
fi

if [[ -d .venv-linux ]]; then
  "$PYTHON_BIN" -m venv --clear .venv-linux
else
  "$PYTHON_BIN" -m venv .venv-linux
fi
.venv-linux/bin/python -m pip install --upgrade pip
if ! .venv-linux/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1,<2.8"; then
  echo "Official PyTorch CPU index unavailable; falling back to the Aliyun mirror."
  .venv-linux/bin/python -m pip install \
    "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.1.2%2Bcpu-cp39-cp39-linux_x86_64.whl"
fi
.venv-linux/bin/python -m pip install "numpy>=1.24,<2" "pandas>=2.0,<3" "matplotlib>=3.7,<4"
.venv-linux/bin/python -m pip install -e . --no-deps
echo "Installed. Activate with: source .venv-linux/bin/activate"
