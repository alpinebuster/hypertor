#!/usr/bin/env bash

# Run in HyperTor's Python environment.
# Usage:
#   `DATA_ROOT=path/to/data HYPERTOR_ROOT=path/to/hypertor METAROCKETC_ROOT=path/to/MeTaRockETC CUDA_VISIBLE_DEVICES=0 bash run_metarocketc_all.sh`

set -euo pipefail

: "${DATA_ROOT:=/data}"
: "${HYPERTOR_ROOT:=/workspace/hypertor}"
: "${METAROCKETC_ROOT:=/workspace/MeTaRockETC}"
: "${RESULT_ROOT:=./results/metarocketc}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${PYTHON:=python}"
: "${NUMBA_THREADS:=4}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$HYPERTOR_ROOT:$METAROCKETC_ROOT:${PYTHONPATH:-}"

SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/metarocketc_tor.py"
for arg in "$@"; do
  case "$arg" in
    --dataset|--dataset=*|--k-shot|--k-shot=*|--tcp-aug|--seed|--seed=*|--output-dir|--output-dir=*)
      echo "Use environment variables for loop-controlled option: $arg" >&2; exit 2;;
  esac
done
for dataset in $DATASETS; do
  for shot in $SHOTS; do
    for aug in $AUGS; do
      extra=()
      case "$aug" in
        aug) extra+=(--tcp-aug);;
        no_aug) ;;
        *) echo "Invalid AUGS entry: $aug" >&2; exit 2;;
      esac
      for seed in $SEEDS; do
        "$PYTHON" "$SCRIPT" \
          --dataset "$dataset" \
          --train-pcap-dir "$DATA_ROOT/$dataset/train" \
          --test-pcap-dir "$DATA_ROOT/$dataset/test" \
          --cache-dir "$CACHE_ROOT/$dataset/cache" \
          --height 3 --seq-len 30 --k-shot "$shot" --q-query 15 \
          --samples-per-label 100 --channels 64 --num-stages 2 --num-features 50000 \
          --inner-steps 5 --inner-lr 0.01 --meta-lr 0.001 --task-num 4 --train-steps 10000 \
          --eval-episodes 1024 --warmup 50 --seed "$seed" --eval-seed 2027 \
          --numba-threads "$NUMBA_THREADS" --device cuda:0 \
          --output-dir "$RESULT_ROOT/$dataset/${shot}shot/$aug/seed$seed" \
          "${extra[@]}" "$@"
      done
    done
  done
done
