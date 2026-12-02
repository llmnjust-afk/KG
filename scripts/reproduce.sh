#!/usr/bin/env bash
# Regenerate every committed result under results/. CPU only, ~3 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results logs

echo "[1/7] generate corpus"
kgor generate --config configs/default.yaml --out data/synthetic | tee logs/generate.log

echo "[2/7] build temporal event graph"
kgor build-graph --config configs/default.yaml | tee logs/build_graph.log

echo "[3/7] leakage + split audit"
kgor audit --config configs/default.yaml | tee results/audit.json

echo "[4/7] validation-only weight search (writes results/main/best.yaml)"
kgor tune --config configs/default.yaml --run-name main | tee logs/tune.log

echo "[5/7] all methods, all queries"
kgor run --config configs/default.yaml --methods all --scene all --run-name main | tee results/main/run.log

echo "[6/7] all methods, held-out scene"
kgor run --config configs/default.yaml --methods all --scene test --run-name test_scene | tee results/test_scene/run.log

echo "[7/7] validation-selected configuration on the held-out scene"
kgor run --config results/main/best.yaml --methods tergra --scene test --run-name tuned_test | tee logs/tuned_test.log

echo "done. summaries:"
find results -name 'summary.md' | sort
