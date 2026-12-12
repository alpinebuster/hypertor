#!/usr/bin/env bash

# Usage: `DATA_ROOT=/data HYPERTOR_ROOT=/workspace/hypertor NETMAMBA_ROOT=/workspace/NetMambaPlus HYPERTOR_PYTHON=/path/to/hypertor/bin/python NETMAMBA_PYTHON=/path/to/NetMambaPlus/bin/python CHECKPOINT=/workspace/NetMambaPlus/checkpoints/fuse3_mamba_pretrain.pth CUDA_VISIBLE_DEVICES=0 bash run_netmambaplus_all.sh`

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${NETMAMBA_ROOT:=$(cd "$HERE/.." && pwd)}"
: "${HYPERTOR_ROOT:=/workspace/hypertor}"
: "${DATA_ROOT:=/data}"
: "${DATA_SPLIT:=test}"
: "${RESULT_ROOT:=./results/netmambaplus}"
: "${CACHE_ROOT:=$DATA_ROOT/netmambaplus_cache}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${HYPERTOR_PYTHON:=python}"
: "${NETMAMBA_PYTHON:=python}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${FLOW_MODE:=bi}"
: "${SIZE_KEY:=sizes}"
: "${DEBIAS:=zero_ip_port}"
: "${AUG_VARIANTS:=2}"
: "${SAMPLES_PER_LABEL:=100}"
: "${DATA_SEED:=2026}"
: "${AUG_SEED:=2000}"
: "${REBUILD_CACHE:=0}"
: "${CHECKPOINT:?Set CHECKPOINT to the official fuse3_mamba pre-training .pth file}"
export CUDA_VISIBLE_DEVICES

[[ -f "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
        --dataset|--dataset=*|--cache|--cache=*|--checkpoint|--checkpoint=*|--k-shot|--k-shot=*|--seed|--seed=*|--output-dir|--output-dir=*|--tcp-aug|--netmamba-root|--netmamba-root=*)
            echo "Use environment variables instead of loop-controlled flag: $arg" >&2; exit 2;;
    esac
done
for dataset in $DATASETS; do
    split_tag="${DATA_SPLIT//\//_}"
    cache="$CACHE_ROOT/$dataset/${split_tag}_${FLOW_MODE}_${SIZE_KEY}_${DEBIAS}_v${AUG_VARIANTS}_a${AUG_SEED}_n${SAMPLES_PER_LABEL}_d${DATA_SEED}.npz"
    if [[ ! -f "$cache" || "$REBUILD_CACHE" == 1 ]]; then
        extra=()
        if [[ -n "${LABEL_MAP_ROOT:-}" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json"); fi
        if [[ -n "${JSON_ROOT:-}" ]]; then extra+=(--data-json "$JSON_ROOT/$dataset/data-$DATA_SPLIT.json"); else extra+=(--pcap-dir "$DATA_ROOT/$dataset/$DATA_SPLIT"); fi
        "$HYPERTOR_PYTHON" "$HERE/prepare_netmambaplus_tor.py" \
            --netmamba-root "$NETMAMBA_ROOT" --hypertor-root "$HYPERTOR_ROOT" \
            --dataset "$dataset" --output "$cache" --flow-mode "$FLOW_MODE" --size-key "$SIZE_KEY" \
            --debias "$DEBIAS" --aug-variants "$AUG_VARIANTS" --aug-seed "$AUG_SEED" \
            --data-seed "$DATA_SEED" --samples-per-label "$SAMPLES_PER_LABEL" "${extra[@]}"
    fi
    for shot in $SHOTS; do
        for aug in $AUGS; do
            extra=()
            case "$aug" in no_aug) ;; aug) extra+=(--tcp-aug);; *) echo "Unknown AUGS value: $aug" >&2; exit 2;; esac
            for seed in $SEEDS; do
                "$NETMAMBA_PYTHON" "$HERE/netmambaplus_tor.py" \
                    --netmamba-root "$NETMAMBA_ROOT" --dataset "$dataset" --cache "$cache" \
                    --checkpoint "$CHECKPOINT" --k-shot "$shot" --q-query 15 \
                    --ft-steps 20 --ft-lr 0.0005 --ft-batch-size 16 --layer-decay 0.75 \
                    --eval-episodes 1024 --warmup 50 --seed "$seed" --eval-seed 2027 --device cuda:0 \
                    --output-dir "$RESULT_ROOT/$dataset/${shot}shot/$aug/seed$seed" \
                    "${extra[@]}" "$@"
            done
        done
    done
done
