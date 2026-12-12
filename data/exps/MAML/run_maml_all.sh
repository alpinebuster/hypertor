#!/usr/bin/env bash

# Run in HyperTor's Python environment.
# Usage:
#   `DATA_ROOT=path/to/data HYPERTOR_ROOT=path/to/hypertor bash run_maml_all.sh`

set -euo pipefail

: "${DATA_ROOT:=/data}"
: "${HYPERTOR_ROOT:=/workspace/hypertor}"
: "${RESULT_ROOT:=./results/maml}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$HYPERTOR_ROOT:${PYTHONPATH:-}"

SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/maml_tor.py"
for dataset in cicdarknet tcub safesurf2025 sc; do
    for shot in 5 10 20; do
        for aug in no_aug aug; do
            extra=()
            if [[ "$aug" == aug ]]; then
                extra+=(--tcp-aug)
            fi

            for seed in $SEEDS; do
                python "$SCRIPT" \
                    --dataset "$dataset" \
                    --train-pcap-dir "$DATA_ROOT/$dataset/train" \
                    --test-pcap-dir "$DATA_ROOT/$dataset/test" \
                    --cache-dir "$CACHE_ROOT/$dataset/cache" \
                    --height 3 \
                    --seq-len 30 \
                    --k-shot "$shot" \
                    --q-query 15 \
                    --samples-per-label 100 \
                    --channels 64 \
                    --norm batch \
                    --inner-steps 5 \
                    --inner-lr 0.1 \
                    --meta-lr 0.001 \
                    --task-num 4 \
                    --train-steps 10000 \
                    --eval-episodes 1024 \
                    --warmup 50 \
                    --seed "$seed" \
                    --eval-seed 2027 \
                    --device cuda:0 \
                    --output-dir "$RESULT_ROOT/$dataset/${shot}shot/$aug/seed$seed" \
                    "${extra[@]}" "$@"
            done
        done
    done
done
