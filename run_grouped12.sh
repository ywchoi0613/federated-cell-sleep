#!/usr/bin/env bash
# Run the twelve-cell experiment from the repository root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CHECK='import numpy, pandas, yaml, torch; import flsim12.model, flsim12.pfl'
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
  if ! "$PY" -c "$CHECK"; then
    echo "[error] The Python environment at $PY lacks required packages. See README.md." >&2
    exit 1
  fi
elif [[ -x .venv/bin/python ]] && .venv/bin/python -c "$CHECK" >/dev/null 2>&1; then
  PY=.venv/bin/python
elif command -v python3 >/dev/null 2>&1 && python3 -c "$CHECK" >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1 && python -c "$CHECK" >/dev/null 2>&1; then
  PY=python
else
  echo "[error] Install the dependencies or set PYTHON=/path/to/python before running this script." >&2
  echo "The twelve-cell runner leaves your Python environment unchanged." >&2
  exit 1
fi
printf '[run] root=%s python=%s\n' "$PWD" "$PY"
"$PY" -c 'import sys, torch; print("Python", sys.version.split()[0], "torch", torch.__version__, flush=True)'
exec "$PY" -u -m flsim12.run "$@"
