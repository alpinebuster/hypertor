#!/usr/bin/env bash
# Standard supervised LEXNet baseline. PCAP flows always come from DarkFlow.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPS="$(cd -- "$HERE/.." && pwd)"
: "${HYPERTOR_ROOT:=$(cd -- "$HERE/../../.." && pwd)}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=$HYPERTOR_ROOT/results/supervised_baselines}"
: "${LOG_ROOT:=$RESULT_ROOT/_logs}"
: "${METHODS:=lexnet}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SEEDS:=2026}"
: "${LEXNET_ROOT:=$EXPS/LEXNet}"
: "${LEXNET_ADAPTER_ROOT:=$EXPS/LEXNet}"
: "${LEXNET_PYTHON:=${HYPERTOR_PYTHON:-python}}"
: "${TRAIN_FRACTION:=0.8}"
: "${VAL_FRACTION:=0.1}"
: "${SPLIT_SEED:=2026}"
: "${SAMPLES_PER_LABEL:=0}"
: "${DATA_SEED:=${PCAP_SAMPLING_SEED:-2026}}"
: "${SEQLEN:=${LEXNET_SEQLEN:-20}}"
: "${MIN_FLOW_PACKETS:=16}"
: "${PACKET_LIMIT:=${LEXNET_PACKET_LIMIT:-$SEQLEN}}"
: "${IDLE_TIMEOUT:=120}"
: "${ACTIVE_TIMEOUT:=3600}"
: "${INCLUDE_UDP:=0}"
: "${PCAP_BACKEND:=darkflow}"
: "${PCAP_DEDUPLICATE:=1}"
: "${RECURSIVE:=1}"
: "${EPOCHS:=1000}"
: "${BATCH_SIZE:=1024}"
: "${WARM_EPOCHS:=5}"
: "${PUSH_FREQ:=20}"
: "${PUSH_START:=10}"
: "${PUSH_LAST_EPOCHS:=20}"
: "${MAX_PROTOTYPES:=0}"
: "${VAL_EVERY:=1}"
: "${VAL_PATIENCE:=0}"
: "${BATCH_LOG_EVERY:=${LEXNET_BATCH_LOG_EVERY:-1}}"
: "${LOG_EVERY:=1}"
: "${LEXNET_DEVICE:=${CUDA_DEVICE:-cuda:0}}"
: "${LABEL_MAP_ROOT:=}"

source "$EXPS/_class_policy.sh"
source "$EXPS/_experiment_logging.sh"

export PYTHONPATH="$LEXNET_ADAPTER_ROOT:$LEXNET_ROOT:$HYPERTOR_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

init_experiment_logging "$0" "$@"

for method in $METHODS; do
  case "${method,,}" in
    lexnet) ;;
    *)
      echo "This supervised launcher currently implements LEXNet only; unsupported method: $method" >&2
      exit 2
      ;;
  esac
done

if [[ "$INCLUDE_UDP" != 0 && "$INCLUDE_UDP" != 1 ]]; then
  echo "INCLUDE_UDP must be 0 or 1" >&2; exit 2
fi
if [[ "$PCAP_DEDUPLICATE" != 0 && "$PCAP_DEDUPLICATE" != 1 ]]; then
  echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2
fi
if [[ "$RECURSIVE" != 0 && "$RECURSIVE" != 1 ]]; then
  echo "RECURSIVE must be 0 or 1" >&2; exit 2
fi
if [[ "$PCAP_BACKEND" != darkflow ]]; then
  echo "PCAP_BACKEND must be darkflow" >&2; exit 2
fi
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
  echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
if [[ ! "$MIN_FLOW_PACKETS" =~ ^[0-9]+$ || "$MIN_FLOW_PACKETS" -lt 16 || "$MIN_FLOW_PACKETS" -gt "$SEQLEN" ]]; then
  echo "MIN_FLOW_PACKETS must be between 16 and SEQLEN" >&2; exit 2
fi
if [[ ! "$PACKET_LIMIT" =~ ^[0-9]+$ || "$PACKET_LIMIT" -lt "$SEQLEN" || "$PACKET_LIMIT" -gt 1024 ]]; then
  echo "PACKET_LIMIT must be between SEQLEN and 1024" >&2; exit 2
fi
if [[ ! "$BATCH_LOG_EVERY" =~ ^[0-9]+$ ]]; then
  echo "BATCH_LOG_EVERY must be a nonnegative integer (0 disables batch diagnostics)" >&2; exit 2
fi

pcap_args=(--pcap-backend "$PCAP_BACKEND" --idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT")
if [[ "$INCLUDE_UDP" == 1 ]]; then pcap_args+=(--include-udp); else pcap_args+=(--no-include-udp); fi
if [[ "$PCAP_DEDUPLICATE" == 1 ]]; then pcap_args+=(--deduplicate); else pcap_args+=(--no-deduplicate); fi
if [[ "$RECURSIVE" == 1 ]]; then pcap_args+=(--recursive); else pcap_args+=(--no-recursive); fi

for dataset in $DATASETS; do
  case "$dataset" in
    sc) data_pcap_dir="$DATA_ROOT/_traces/_raw/SC/TOR" ;;
    safesurf2025) data_pcap_dir="$DATA_ROOT/_traces/_raw/SafeSurf-Darknet-2025/Tor" ;;
    tcub) data_pcap_dir="$DATA_ROOT/_traces/_raw/darknet-dataset-2020/tor" ;;
    cicdarknet) data_pcap_dir="$DATA_ROOT/_traces/_raw/ISCX-Tor-NonTor-2017/Tor" ;;
    *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
  esac

  class_labels="${CLASS_LABELS:-$(experiment_global_labels "$dataset")}"
  if [[ -n "${DATA_PCAP_DIR:-}" ]]; then
    if [[ "$DATASETS" == *" "* ]]; then
      echo "DATA_PCAP_DIR can only be used with one DATASETS entry" >&2; exit 2
    fi
    data_pcap_dir="$DATA_PCAP_DIR"
  fi
  if [[ ! -d "$data_pcap_dir" ]]; then
    echo "PCAP directory does not exist for dataset '$dataset': $data_pcap_dir" >&2
    exit 1
  fi

  label_map_args=()
  if [[ -n "${LABEL_MAP:-}" ]]; then
    label_map_args+=(--label-map "$LABEL_MAP")
  elif [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
    label_map_args+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
  fi

  split_tag="labels${class_labels//,/\_}_samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_val${VAL_FRACTION//./p}_split${SPLIT_SEED}_seqlen${SEQLEN}_minflow${MIN_FLOW_PACKETS}_packet${PACKET_LIMIT}_darkflow_idle${IDLE_TIMEOUT//./p}_active${ACTIVE_TIMEOUT}_sweep60_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_rec${RECURSIVE}"
  for seed in $SEEDS; do
    output_dir="$RESULT_ROOT/$dataset/lexnet/$split_tag/epochs${EPOCHS}_batch${BATCH_SIZE}_warm${WARM_EPOCHS}_push${PUSH_FREQ}_head${PUSH_LAST_EPOCHS}_ve${VAL_EVERY}_pat${VAL_PATIENCE}/seed${seed}"
    run_logged "$output_dir" "$LEXNET_PYTHON" "$HERE/lexnet_supervised.py" \
      --lexnet-root "$LEXNET_ROOT" \
      --lexnet-adapter-root "$LEXNET_ADAPTER_ROOT" \
      --hypertor-root "$HYPERTOR_ROOT" \
      --dataset "$dataset" --labels "$class_labels" \
      --data-pcap-dir "$data_pcap_dir" --cache-dir "$CACHE_ROOT/$dataset/cache" \
      --train-fraction "$TRAIN_FRACTION" --val-fraction "$VAL_FRACTION" \
      --split-seed "$SPLIT_SEED" --samples-per-label "$SAMPLES_PER_LABEL" \
      --data-seed "$DATA_SEED" --seqlen "$SEQLEN" \
      --packet-limit "$PACKET_LIMIT" --min-flow-packets "$MIN_FLOW_PACKETS" \
      --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --warm-epochs "$WARM_EPOCHS" \
      --push-freq "$PUSH_FREQ" --push-start "$PUSH_START" \
      --push-last-epochs "$PUSH_LAST_EPOCHS" --max-prototypes "$MAX_PROTOTYPES" \
      --val-every "$VAL_EVERY" --val-patience "$VAL_PATIENCE" \
      --batch-log-every "$BATCH_LOG_EVERY" --log-every "$LOG_EVERY" \
      --seed "$seed" --device "$LEXNET_DEVICE" --output-dir "$output_dir" \
      "${pcap_args[@]}" "${label_map_args[@]}" "$@"
  done
done
