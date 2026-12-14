#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage: ./install.sh [--check-only]

Default: prepare a local .venv only when network installation is explicitly enabled.
Environment:
  G1_F3_ALLOW_NETWORK_INSTALL=1  install frozen deployment requirements from a reviewed mirror
  G1_F3_INSTALL_SIM=1            additionally install optional MuJoCo
  G1_F3_REQUIREMENTS_FILE=...    override the deployment requirements file
  G1_F3_SKIP_INSTALL=1           do not create or modify an environment
  PYTHON_BIN=python3              select the Python executable
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

if [[ "${1:-}" == "--check-only" ]]; then
  exec "${PYTHON_BIN}" -m compileall -q "${ROOT}/g1_box_push_deploy" "${ROOT}/runtime" "${ROOT}/tools" "${ROOT}/planner"
fi

"${PYTHON_BIN}" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required")
print(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
PY

echo "G1 F3 deployment package: software-only installer"
echo "Default safety: no serial, DDS, LowState, or LowCmd interface is opened."

if [[ "${G1_F3_SKIP_INSTALL:-0}" == "1" ]]; then
  echo "Dependency installation skipped by G1_F3_SKIP_INSTALL=1"
  exit 0
fi

if [[ "${G1_F3_ALLOW_NETWORK_INSTALL:-0}" != "1" ]]; then
  echo "No dependency download requested. This is intentional."
  echo "Install from a reviewed mirror with:"
  echo "  G1_F3_ALLOW_NETWORK_INSTALL=1 ./install.sh"
  echo "Or install requirements-lock.txt from a local wheelhouse, then run:"
  echo "  G1_F3_SKIP_INSTALL=1 ./install.sh"
  exit 0
fi

if [[ ! -d "${ROOT}/.venv" ]]; then
  "${PYTHON_BIN}" -m venv --system-site-packages "${ROOT}/.venv"
fi
VENV_PYTHON="${ROOT}/.venv/bin/python"
"${VENV_PYTHON}" -m pip install --upgrade pip
DEPLOY_REQUIREMENTS="${G1_F3_REQUIREMENTS_FILE:-${ROOT}/requirements-deploy.txt}"
"${VENV_PYTHON}" -m pip install -r "${DEPLOY_REQUIREMENTS}"
if [[ "${G1_F3_INSTALL_SIM:-0}" == "1" ]]; then
  "${VENV_PYTHON}" -m pip install -r "${ROOT}/requirements-sim.txt"
fi
echo "Environment created at ${ROOT}/.venv"
echo "Run: ${ROOT}/.venv/bin/python tools/self_check.py"
