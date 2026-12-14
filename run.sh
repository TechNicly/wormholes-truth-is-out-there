#!/usr/bin/env bash
# One-command setup + run (Linux/macOS). Extra arguments go to main.py.
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt -q
.venv/bin/python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || \
  .venv/bin/python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128 -q || true
.venv/bin/python main.py "$@"
