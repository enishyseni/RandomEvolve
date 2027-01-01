#!/bin/bash
# Usage: bash run_local.sh [params] [name]    e.g.  bash run_local.sh 100M mid
set -e
cd "$(dirname "$0")"
PARAMS="${1:-10M}"
NAME="${2:-tiny}"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q numpy torch transformers
[ -f "$NAME/config.json" ] || python randomevolve.py --params "$PARAMS" --out "$NAME"
python run_model.py "$NAME"
