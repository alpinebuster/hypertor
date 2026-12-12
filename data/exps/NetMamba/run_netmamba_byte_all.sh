#!/usr/bin/env bash

# Usage: `DATA_ROOT=/data NETMAMBA_ROOT=/workspace/NetMamba CHECKPOINT=/workspace/NetMamba/checkpoints/pre-train.pth CUDA_VISIBLE_DEVICES=0 bash run_netmamba_byte_all.sh`

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${NETMAMBA_ROOT:=$(cd "$HERE" && pwd)}"
: "${DATA_ROOT:=/data}"
: "${DATA_SPLIT:=test}"
: "${RESULT_ROOT:=./results/netmamba}"
: "${CACHE_ROOT:=$DATA_ROOT/netmamba_byte_cache}"
: "${CHECKPOINT:=$NETMAMBA_ROOT/checkpoints/pre-train.pth}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${SEEDS:=2026}"
: "${INPUT_KIND:=capture}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${PYTHON:=python}"
: "${LABEL_MAP_ROOT:=}"
export CUDA_VISIBLE_DEVICES

# Do not override dimensions managed by the loop via extra arguments.
for arg in "$@"; do
    case "${arg%%=*}" in
        --dataset|--k-shot|--seed|--output-dir|--tcp-aug|--clean-test|--train-steps|--n-way|--labels)
            echo "Do not pass $arg globally; use DATASETS/SHOTS/SEEDS or run the Python script for a specific dataset." >&2
            exit 2;;
    esac
done
for dataset in $DATASETS; do
    extra=()
    if [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
        extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
    fi
    pool="$DATA_ROOT/$dataset"
    if [[ -n "$DATA_SPLIT" && "$DATA_SPLIT" != . ]]; then pool="$pool/$DATA_SPLIT"; fi
    for shot in $SHOTS; do
        for seed in $SEEDS; do
            "$PYTHON" "$HERE/netmamba_byte_tor.py" \
                --netmamba-root "$NETMAMBA_ROOT" \
                --dataset "$dataset" --pcap-dir "$pool" \
                --input-kind "$INPUT_KIND" --cache-dir "$CACHE_ROOT/$dataset" \
                --checkpoint "$CHECKPOINT" --k-shot "$shot" --q-query 15 \
                --ft-steps 20 --ft-lr 0.0005 --ft-batch-size 16 \
                --eval-episodes 1024 --warmup 50 --seed "$seed" --eval-seed 2027 \
                --device cuda:0 --output-dir "$RESULT_ROOT/$dataset/${shot}shot/no_aug/seed$seed" \
                "${extra[@]}" "$@"
        done
    done
done
