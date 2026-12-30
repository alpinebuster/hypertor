#!/usr/bin/env bash
# Single HyperTor PCAP pool; two Python environments are intentionally separate.
# DATA_ROOT contains _traces/. CACHE_ROOT is the same as the other baselines.
# Usage:
#   `DATA_ROOT=/workspace/hypertor/data HYPERTOR_ROOT=/workspace/hypertor NETMAMBAPLUS_ROOT=/workspace/NetMambaPlus HYPERTOR_PYTHON=/path/to/hypertor-poetry/bin/python NETMAMBAPLUS_PYTHON=/path/to/pyenv/versions/netmambaplus/bin/python CHECKPOINT=/workspace/NetMambaPlus/checkpoints/fuse3_mamba_pretrain.pth CUDA_VISIBLE_DEVICES=0 bash run_netmambaplus_all.sh`
#
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# This checkout vendors NetMambaPlus under data/exps/NetMambaPlus. Resolve
# roots from the launcher location so it can be started from any working dir.
PROJECT_ROOT="$(cd -- "$HERE/../../.." && pwd)"
: "${NETMAMBAPLUS_ROOT:=$HERE}"
: "${HYPERTOR_ROOT:=$PROJECT_ROOT}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${RESULT_ROOT:=./results/netmambaplus}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${HYPERTOR_PYTHON:=python}"
: "${NETMAMBAPLUS_PYTHON:=${PYENV_ROOT:-$HOME/.pyenv}/versions/netmambaplus/bin/python}"
if ! command -v "$NETMAMBAPLUS_PYTHON" >/dev/null 2>&1; then
  echo "NetMambaPlus interpreter not found or not executable: $NETMAMBAPLUS_PYTHON; set NETMAMBAPLUS_PYTHON or configure pyenv netmambaplus." >&2
  exit 1
fi
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${FLOW_MODE:=bi}"
: "${SIZE_KEY:=signed_sizes}"
: "${DEBIAS:=zero_ip_port}"
: "${AUG_VARIANTS:=0}"
: "${MIN_FLOW_PACKETS:=5}"
: "${PCAP_SAMPLING_SEED:=${DATA_SEED:-2026}}"
: "${TRAIN_FRACTION:=0.8}"
: "${VAL_FRACTION:=0.1}"
: "${Q_QUERY:=15}"
: "${ADAPTIVE_QUERY:=1}"
# Adaptive K/Q is enabled by default; set ADAPTIVE_QUERY=0 to keep fixed episodes.
for arg in "$@"; do
  if [[ "$arg" == --adaptive-query ]]; then ADAPTIVE_QUERY=1; fi
done
adaptive_args=()
case "$ADAPTIVE_QUERY" in
  0) adaptive_args+=(--no-adaptive-query);;
  1) adaptive_args+=(--adaptive-query);;
  *) echo "ADAPTIVE_QUERY must be 0 or 1" >&2; exit 2;;
esac
if [[ "$ADAPTIVE_QUERY" == 1 ]]; then
  : "${SAMPLES_PER_LABEL:=0}"
  : "${RECURSIVE:=1}"
fi
: "${SAMPLES_PER_LABEL:=0}"
if [[ ! "$Q_QUERY" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_QUERY must be a positive integer" >&2; exit 2
fi
: "${SPLIT_SEED:=2026}"
: "${INCLUDE_UDP:=0}"
: "${PCAP_BACKEND:=darkflow}"
: "${PCAP_DEDUPLICATE:=1}"
: "${AUG_SEED:=2000}"
: "${SEQLEN:=20}"
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
    echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
: "${PACKET_LIMIT:=$(( SEQLEN > 256 ? SEQLEN : 256 ))}"
: "${IDLE_TIMEOUT:=30}"
: "${ACTIVE_TIMEOUT:=120}"
: "${RECURSIVE:=1}"
: "${FINGERPRINT:=stat}"
: "${REBUILD_CACHE:=0}"
: "${LABEL_MAP_ROOT:=}"
: "${CHECKPOINT:=$NETMAMBAPLUS_ROOT/fuse3_mamba_pretrain.pth}"
export CUDA_VISIBLE_DEVICES
source "$HERE/../_class_policy.sh"
source "$HERE/../_experiment_logging.sh"
ensure_timestamped_result_root
init_experiment_logging "$0" "$@"

[[ -f "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; }
# A ZIP/checkout may contain only a Git LFS pointer, not model weights.
if head -c 42 -- "$CHECKPOINT" | grep -aqxF "version https://git-lfs.github.com/spec/v1"; then
    echo "Checkpoint is a Git LFS pointer, not weights: $CHECKPOINT; fetch the real checkpoint first." >&2
    exit 1
fi

[[ -f "$HYPERTOR_ROOT/hypertor/core/pcap_cache.py" ]] || { echo "Not a HyperTor checkout: $HYPERTOR_ROOT" >&2; exit 1; }
[[ -f "$HERE/prepare_netmambaplus_tor.py" && -f "$HERE/netmambaplus_tor.py" ]] || { echo "NetMambaPlus launcher scripts are missing under: $HERE" >&2; exit 1; }
[[ -f "$NETMAMBAPLUS_ROOT/dataset_scripts/dataset_mm_bi_common.py" && -f "$NETMAMBAPLUS_ROOT/dataset_scripts/dataset_json_common.py" && -f "$NETMAMBAPLUS_ROOT/src/util/loader_model.py" ]] || { echo "Not a NetMambaPlus checkout: $NETMAMBAPLUS_ROOT" >&2; exit 1; }
[[ "$FLOW_MODE" == bi ]] || { echo "Shared HyperTor Flow IDs require FLOW_MODE=bi" >&2; exit 2; }
[[ -z "${JSON_ROOT:-}" ]] || { echo "Legacy JSON_ROOT cannot prove shared HyperTor Flow IDs; use raw PCAPs" >&2; exit 2; }
for arg in "$@"; do
    case "${arg%%=*}" in
        --dataset|--cache|--checkpoint|--labels|--k-shot|--q-query|--seed|--output-dir|--tcp-aug|--netmambaplus-root|--hypertor-root|--train-fraction|--split-seed|--pcap-dir|--data-pcap-dir|--cache-dir|--samples-per-label|--data-seed|--pcap-sampling-seed|--min-flow-packets|--min-packets|--data-json|--flow-mode|--size-key|--debias|--aug-variants|--aug-seed|--packet-limit|--label-map|--recursive|--fingerprint|--rebuild-cache|--include-udp|--no-include-udp|--pcap-backend|--deduplicate|--no-deduplicate|--active-timeout|--idle-timeout|--seqlen|--seq-len)
            echo "Use environment variables instead of loop/preparation-controlled flag: $arg" >&2; exit 2;;
    esac
done
for aug in $AUGS; do
    case "$aug" in
        no_aug|aug) ;;
        *) echo "Unknown AUGS value: $aug" >&2; exit 2;;
    esac
done
prep_aug_variants=0
prep_aug_args=()
[[ "$AUG_VARIANTS" == "0" ]] || {
    echo "AUG_VARIANTS must be 0: NetMamba+ few-shot Validation/Test caches are clean-only" >&2
    exit 2
}
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
    echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
if [[ ! "$PACKET_LIMIT" =~ ^[0-9]+$ || "$PACKET_LIMIT" -lt "$SEQLEN" || "$PACKET_LIMIT" -gt 1024 ]]; then
    echo "PACKET_LIMIT must be between SEQLEN and 1024" >&2; exit 2
fi
if [[ "$INCLUDE_UDP" != 0 && "$INCLUDE_UDP" != 1 ]]; then echo "INCLUDE_UDP must be 0 or 1" >&2; exit 2; fi
include_udp_args=()
if [[ "$INCLUDE_UDP" == 1 ]]; then include_udp_args+=(--include-udp); else include_udp_args+=(--no-include-udp); fi
case "$RECURSIVE" in
  0) include_udp_args+=(--no-recursive);;
  1) include_udp_args+=(--recursive);;
  *) echo "RECURSIVE must be 0 or 1" >&2; exit 2;;
esac
case "$PCAP_BACKEND" in darkflow) ;; *) echo "Invalid PCAP_BACKEND" >&2; exit 2;; esac
case "$PCAP_DEDUPLICATE" in 0) include_udp_args+=(--no-deduplicate);; 1) include_udp_args+=(--deduplicate);; *) echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2;; esac
include_udp_args+=(--pcap-backend "$PCAP_BACKEND" --idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT")
sequence_tag=""
if [[ "$PCAP_BACKEND" == darkflow ]]; then sequence_tag="seqdarkflow_v5_"; fi
split_tag="samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_split${SPLIT_SEED}_backend${PCAP_BACKEND}_flowdarkflow_idle${IDLE_TIMEOUT//./p}_active${ACTIVE_TIMEOUT}_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_size${SIZE_KEY}_debias${DEBIAS}_${sequence_tag}flow_disjoint_support_query_val_v10_nominal_bibyte10x160_seqlen${SEQLEN}_packet${PACKET_LIMIT}"
if [[ "$Q_QUERY" != 15 ]]; then split_tag="${split_tag}_q${Q_QUERY}"; fi
if [[ "$ADAPTIVE_QUERY" == 1 ]]; then split_tag="${split_tag}_adaptivekq${Q_QUERY}_samples${SAMPLES_PER_LABEL}"; fi
if [[ -n "${DATA_PCAP_DIR:-}${CLASS_LABELS:-}" ]]; then
  read -r -a selected_datasets <<< "$DATASETS"
  if (( ${#selected_datasets[@]} != 1 )); then
    echo "DATA_PCAP_DIR and CLASS_LABELS require a single DATASETS entry" >&2; exit 2
  fi
fi
for dataset in $DATASETS; do
    case "$dataset" in
        sc) data_pcap_dir="$DATA_ROOT/_traces/_raw/SC/TOR" ;;
        safesurf2025) data_pcap_dir="$DATA_ROOT/_traces/_raw/SafeSurf-Darknet-2025/Tor" ;;
        tcub) data_pcap_dir="$DATA_ROOT/_traces/_raw/darknet-dataset-2020/tor" ;;
        cicdarknet) data_pcap_dir="$DATA_ROOT/_traces/_raw/ISCX-Tor-NonTor-2017/TOR" ;;
        *) echo "Unsupported dataset: $dataset" >&2; exit 2;;
    esac
    class_labels="${CLASS_LABELS:-$(experiment_global_labels "$dataset")}"
    data_pcap_dir="${DATA_PCAP_DIR:-$data_pcap_dir}"
    [[ -d "$data_pcap_dir" ]] || { echo "PCAP directory missing for $dataset: $data_pcap_dir" >&2; exit 1; }
    prep_extra=()
    if [[ -n "${LABEL_MAP:-}" ]]; then
      prep_extra+=(--label-map "$LABEL_MAP")
    elif [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
        prep_extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
    fi
    if [[ "$REBUILD_CACHE" == 1 ]]; then prep_extra+=(--rebuild-cache); fi
    # A split is shot-dependent: reserve the smallest Test capacity for this K/Q
    # before preparing the paired cache. Reuse it across augmentation/seeds only.
    for shot in $SHOTS; do
        prep_work_dir="$RESULT_ROOT/_work/prepare/$dataset/${shot}shot"
        echo "[PREPARE] dataset=$dataset k=$shot q=$Q_QUERY adaptive=$ADAPTIVE_QUERY train_fraction=$TRAIN_FRACTION split_seed=$SPLIT_SEED pcap_backend=$PCAP_BACKEND flow_mode=darkflow byte_backend=darkflow cache_augmentation=disabled python=$HYPERTOR_PYTHON"
        cache="$(run_logged_capture "$prep_work_dir" env "PYTHONPATH=$HYPERTOR_ROOT:${PYTHONPATH:-}" "$HYPERTOR_PYTHON" "$HERE/prepare_netmambaplus_tor.py" \
            --netmambaplus-root "$NETMAMBAPLUS_ROOT" --hypertor-root "$HYPERTOR_ROOT" \
            --dataset "$dataset" --data-pcap-dir "$data_pcap_dir" --cache-dir "$CACHE_ROOT/$dataset/cache" \
            --flow-mode "$FLOW_MODE" --size-key "$SIZE_KEY" --debias "$DEBIAS" \
            --train-fraction "$TRAIN_FRACTION" --split-seed "$SPLIT_SEED" \
            --k-shot "$shot" --q-query "$Q_QUERY" "${adaptive_args[@]}" \
            --samples-per-label "$SAMPLES_PER_LABEL" --pcap-sampling-seed "$PCAP_SAMPLING_SEED" \
            --min-flow-packets "$MIN_FLOW_PACKETS" --seqlen "$SEQLEN" --packet-limit "$PACKET_LIMIT" \
            "${include_udp_args[@]}" \
            --fingerprint "$FINGERPRINT" --aug-variants "$prep_aug_variants" --aug-seed "$AUG_SEED" "${prep_aug_args[@]}" \
            --print-cache-path "${prep_extra[@]}")"
        validation_cache="$(run_logged_capture "${prep_work_dir}/validation" env "PYTHONPATH=$HYPERTOR_ROOT:${PYTHONPATH:-}" "$HYPERTOR_PYTHON" "$HERE/prepare_netmambaplus_tor.py" \
            --netmambaplus-root "$NETMAMBAPLUS_ROOT" --hypertor-root "$HYPERTOR_ROOT" \
            --dataset "$dataset" --data-pcap-dir "$data_pcap_dir" --cache-dir "$CACHE_ROOT/$dataset/cache" \
            --flow-mode "$FLOW_MODE" --size-key "$SIZE_KEY" --debias "$DEBIAS" \
            --train-fraction "$TRAIN_FRACTION" --split-seed "$SPLIT_SEED" \
            --k-shot "$shot" --q-query "$Q_QUERY" "${adaptive_args[@]}" \
            --samples-per-label "$SAMPLES_PER_LABEL" --pcap-sampling-seed "$PCAP_SAMPLING_SEED" \
            --min-flow-packets "$MIN_FLOW_PACKETS" --seqlen "$SEQLEN" --packet-limit "$PACKET_LIMIT" \
            "${include_udp_args[@]}" \
            --fingerprint "$FINGERPRINT" --aug-variants "$prep_aug_variants" --aug-seed "$AUG_SEED" "${prep_aug_args[@]}" \
            --pool train --print-cache-path "${prep_extra[@]}")"
        [[ -f "$cache" && "$cache" == *.npz ]] || { echo "Preparation did not return a valid .npz cache: $cache" >&2; exit 1; }
        echo "[PREPARE READY] dataset=$dataset shot=$shot cache=$cache"
        for aug in $AUGS; do
            ft_aug_args=()
            if [[ "$aug" == aug ]]; then ft_aug_args+=(--tcp-aug); fi
            for seed in $SEEDS; do
                output_dir="$RESULT_ROOT/$dataset/${shot}shot/$aug/$split_tag/seed$seed"
                run_logged "$output_dir" env "PYTHONPATH=$NETMAMBAPLUS_ROOT:$NETMAMBAPLUS_ROOT/src:${PYTHONPATH:-}" "$NETMAMBAPLUS_PYTHON" "$HERE/netmambaplus_tor.py" \
                    --netmambaplus-root "$NETMAMBAPLUS_ROOT" --dataset "$dataset" --cache "$cache" --validation-cache "$validation_cache" \
                    --labels "$class_labels" \
                    --train-fraction "$TRAIN_FRACTION" --split-seed "$SPLIT_SEED" \
                    --checkpoint "$CHECKPOINT" --k-shot "$shot" --q-query "$Q_QUERY" \
                    --seqlen "$SEQLEN" --ft-steps 20 --ft-lr 0.0005 --ft-batch-size 16 --layer-decay 0.75 \
                    --eval-episodes 1024 --warmup 50 --seed "$seed" --eval-seed 2027 --device cuda:0 \
                    --output-dir "$output_dir" \
                    "${adaptive_args[@]}" "${ft_aug_args[@]}" "$@"
            done
        done
    done

done
