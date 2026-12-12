#!/usr/bin/env bash
# Project Python launcher.
#
# Some desktop sandboxes / launchers rewrite ``sys.executable`` of any interpreter they
# start, which breaks the ``pyvenv.cfg`` based virtual-environment detection.  This
# wrapper runs the project's interpreter with the venv site-packages and ``src/`` put on
# the path explicitly, so it works regardless of how the parent process was started.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${TFT_PYTHON:-}" ]; then
  for cand in "$ROOT"/.venv/bin/python3.1? "$ROOT"/.venv/bin/python3 "$ROOT"/.venv/bin/python; do
    if [ -e "$cand" ]; then TFT_PYTHON="$(readlink -f "$cand")"; break; fi
  done
fi
: "${TFT_PYTHON:?no interpreter found in .venv; see README (Installation)}"
export PYTHONPATH="$ROOT/src:$ROOT/.venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
unset __PYVENV_LAUNCHER__ 2>/dev/null || true
exec "$TFT_PYTHON" "$@"
