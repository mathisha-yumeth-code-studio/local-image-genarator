#!/usr/bin/env bash
# Linux/macOS: create venv, install the right PyTorch + deps, download SD 1.5 + Tiny SD.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python run.py setup "$@"
python run.py bootstrap
echo; echo "Installed. Start with: ./start.sh"
