#!/bin/bash
# A python for runners that call $PO_PY (run_po_sand_eval_v2.sh, run_po_pour_eval.sh), with run_with_stubs.py in front of every script (Lab 2026-12-08;
# Coder2). "py_with_stubs.sh <script.py> args" runs the script through run_with_stubs.py; any other call ("-c ...", "-I ...") goes to the real python.
# PO_STUB_REAL_PY: the env's python (required). Usage: PO_PY=<this folder>/py_with_stubs.sh PO_STUB_REAL_PY=<the env's python> bash <runner> ...
set -euo pipefail
REAL=${PO_STUB_REAL_PY:?set PO_STUB_REAL_PY to the env python}
case "${1:-}" in
  *.py) exec "$REAL" "$(cd "$(dirname "$0")" && pwd)/run_with_stubs.py" "$@" ;;
  *) exec "$REAL" "$@" ;;
esac
