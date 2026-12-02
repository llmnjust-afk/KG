#!/usr/bin/env bash
# Multi-seed evaluation at 200 queries (plan steps 1-2).
# Each seed gets its own corpus, graph cache and run directory.
#   bash scripts/multiseed.sh [seed ...]
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${*:-"13 29 47 71 97"}
mkdir -p results/multiseed cache/multiseed logs

for s in $SEEDS; do
  echo "=== seed $s ==="
  D="data/multiseed/seed_$s"
  G="cache/multiseed/seed_$s/graph.pkl"
  kgor generate    --config configs/scale.yaml --out "$D" --set seed="$s"
  kgor build-graph --config configs/scale.yaml --data "$D" --graph "$G"
  kgor run --config configs/scale.yaml --data "$D" --graph "$G" \
      --methods all --scene all  --run-name "seed_$s" --out results/multiseed
  kgor run --config configs/scale.yaml --data "$D" --graph "$G" \
      --methods all --scene test --run-name "seed_${s}_test" --out results/multiseed
done
echo "multiseed done"
