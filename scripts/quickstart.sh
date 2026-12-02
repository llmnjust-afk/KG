#!/usr/bin/env bash
# Minimal path: install, test, smoke test. Takes ~1 minute on a laptop CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m pip install -e ".[dev]" --quiet
python3 -m pytest tests -q
kgor verify --config configs/default.yaml --workdir cache/verify
echo "quickstart ok"
