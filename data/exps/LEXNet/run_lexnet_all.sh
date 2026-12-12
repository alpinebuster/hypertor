#!/usr/bin/env bash

# Run in HyperTor's Python environment.
# Usage:
#   `DATA_ROOT=/data HYPERTOR_ROOT=/workspace/hypertor LEXNET_ROOT=/workspace/LEXNet CUDA_VISIBLE_DEVICES=0 bash run_lexnet_all.sh`
#   `DATASETS="sc" SHOTS="10" AUGS="no_aug aug" RESULT_ROOT="./results/debug_lexnet" bash run_lexnet_all.sh --train-steps 2 --source-warm-steps 0 --source-head-steps 1 --batch-size 16 --ft-steps 2 --ft-head-steps 1 --eval-episodes 5 --warmup 2 --log-every 1`

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${LEXNET_ROOT:=$HERE}"
: "${HYPERTOR_ROOT:=/workspace/hypertor}"
: "${DATA_ROOT:=/data}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=./results/lexnet}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${PYTHON:=python}"
: "${TRAIN_SPLIT:=train}"
: "${TEST_SPLIT:=test}"
: "${LABEL_MAP_ROOT:=}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$LEXNET_ROOT:$HYPERTOR_ROOT:${PYTHONPATH:-}"

# Prevent global CLI options from invalidating the experiment grid
for arg in "$@"; do
  case "${arg%%=*}" in
    --dataset|--k-shot|--seed|--tcp-aug|--output-dir|--source-checkpoint|--train-pcap-dir|--test-pcap-dir|--cache-dir|--lexnet-root|--hypertor-root)
      echo "Use batch environment variables instead of $arg" >&2; exit 2;;
  esac
done
for dataset in $DATASETS; do
  for aug in $AUGS; do
    extra=()
    case "$aug" in no_aug) ;; aug) extra+=(--tcp-aug);; *) echo "Invalid AUGS: $aug" >&2; exit 2;; esac
    if [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
      extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
    fi
    for seed in $SEEDS; do
      checkpoint="$RESULT_ROOT/$dataset/source/$aug/seed$seed/lexnet_source.pt"
      for shot in $SHOTS; do
        "$PYTHON" "$HERE/lexnet_tor.py" \
          --lexnet-root "$LEXNET_ROOT" --hypertor-root "$HYPERTOR_ROOT" \
          --dataset "$dataset" \
          --train-pcap-dir "$DATA_ROOT/$dataset/$TRAIN_SPLIT" \
          --test-pcap-dir "$DATA_ROOT/$dataset/$TEST_SPLIT" \
          --cache-dir "$CACHE_ROOT/$dataset/cache" \
          --k-shot "$shot" --q-query 15 --samples-per-label 100 \
          --train-steps 10000 --ft-steps 20 --eval-episodes 1024 --warmup 50 \
          --seed "$seed" --eval-seed 2027 --device cuda:0 \
          --source-checkpoint "$checkpoint" \
          --output-dir "$RESULT_ROOT/$dataset/${shot}shot/$aug/seed$seed" \
          "${extra[@]}" "$@"
      done
    done
  done
done
