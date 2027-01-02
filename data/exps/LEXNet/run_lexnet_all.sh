#!/usr/bin/env bash
#
# Run in HyperTor's Python environment.
# One PCAP root per dataset. HyperTor's raw-flow cache is reused; LEXNet
# performs a deterministic, class-stratified flow-level train/test split.
# DATA_ROOT must point to the directory containing _traces/.
# Usage:
#   `DATA_ROOT=/data CACHE_ROOT=/data/cache HYPERTOR_ROOT=/workspace/hypertor LEXNET_ROOT=/workspace/LEXNet CUDA_VISIBLE_DEVICES=0 bash run_lexnet_all.sh`
#   `DATASETS="sc" SHOTS="10" AUGS="no_aug aug" RESULT_ROOT="./results/debug_lexnet" bash run_lexnet_all.sh --source-epochs 2 --source-warm-epochs 0 --source-push-freq 1 --source-push-start 1 --source-push-last-epochs 1 --source-batch-size 16 --batch-size 16 --ft-steps 2 --ft-head-steps 1 --eval-episodes 5 --warmup 2 --log-every 1`
#
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${LEXNET_ROOT:=$HERE}"
: "${HYPERTOR_ROOT:=$(cd -- "$HERE/../../.." && pwd)}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=./results/lexnet}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${PYTHON:=python}"
: "${TRAIN_FRACTION:=0.8}"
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
if [[ ! "$Q_QUERY" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_QUERY must be a positive integer" >&2; exit 2
fi
: "${SAMPLES_PER_LABEL:=0}"
: "${SPLIT_SEED:=2026}"
: "${SEQLEN:=20}"
: "${MIN_FLOW_PACKETS:=16}"
: "${PACKET_LIMIT:=$SEQLEN}"
: "${INCLUDE_UDP:=0}"
: "${PCAP_BACKEND:=darkflow}"
: "${PCAP_DEDUPLICATE:=1}"
: "${IDLE_TIMEOUT:=30}"
: "${ACTIVE_TIMEOUT:=120}"
: "${BATCH_LOG_EVERY:=${LEXNET_BATCH_LOG_EVERY:-1}}"
: "${RECURSIVE:=1}"
: "${LABEL_MAP_ROOT:=}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$LEXNET_ROOT:$HYPERTOR_ROOT:${PYTHONPATH:-}"
source "$HERE/../_class_policy.sh"
source "$HERE/../_experiment_logging.sh"
ensure_timestamped_result_root
init_experiment_logging "$0" "$@"

# Prevent global CLI options from invalidating the experiment grid.
for arg in "$@"; do
  case "${arg%%=*}" in
    --dataset|--samples-per-label|--k-shot|--q-query|--seed|--train-labels|--test-labels|--tcp-aug|--output-dir|--source-checkpoint|--data-pcap-dir|--cache-dir|--lexnet-root|--hypertor-root|--train-fraction|--split-seed|--include-udp|--no-include-udp|--pcap-backend|--deduplicate|--no-deduplicate|--active-timeout|--idle-timeout)
      echo "Use batch environment variables instead of $arg" >&2; exit 2;;
  esac
done

if [[ "$INCLUDE_UDP" != 0 && "$INCLUDE_UDP" != 1 ]]; then
  echo "INCLUDE_UDP must be 0 or 1" >&2
  exit 2
fi
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
  echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
if [[ ! "$MIN_FLOW_PACKETS" =~ ^[0-9]+$ || "$MIN_FLOW_PACKETS" -lt 1 || "$MIN_FLOW_PACKETS" -gt "$SEQLEN" ]]; then
  echo "MIN_FLOW_PACKETS must be between 1 and SEQLEN" >&2; exit 2
fi
if [[ ! "$PACKET_LIMIT" =~ ^[0-9]+$ || "$PACKET_LIMIT" -lt "$SEQLEN" || "$PACKET_LIMIT" -gt 1024 ]]; then
  echo "PACKET_LIMIT must be between SEQLEN and 1024" >&2; exit 2
fi
include_udp_args=()
if [[ "$INCLUDE_UDP" == 1 ]]; then include_udp_args+=(--include-udp); else include_udp_args+=(--no-include-udp); fi
case "$PCAP_BACKEND" in darkflow) ;; *) echo "Invalid PCAP_BACKEND" >&2; exit 2;; esac
case "$PCAP_DEDUPLICATE" in 0) include_udp_args+=(--no-deduplicate);; 1) include_udp_args+=(--deduplicate);; *) echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2;; esac
case "$RECURSIVE" in
  0) include_udp_args+=(--no-recursive);;
  1) include_udp_args+=(--recursive);;
  *) echo "RECURSIVE must be 0 or 1" >&2; exit 2;;
esac
include_udp_args+=(--pcap-backend "$PCAP_BACKEND" --idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT")
split_tag="samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_split${SPLIT_SEED}_seqlen${SEQLEN}_minflow${MIN_FLOW_PACKETS}_packet${PACKET_LIMIT}_backend${PCAP_BACKEND}_flowdarkflow_idle${IDLE_TIMEOUT//./p}_active${ACTIVE_TIMEOUT}_sweep60_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_clean_support_query_val_v9_nominal_epoch_source"
if [[ "$Q_QUERY" != 15 ]]; then split_tag="${split_tag}_q${Q_QUERY}"; fi
if [[ "$ADAPTIVE_QUERY" == 1 ]]; then split_tag="${split_tag}_adaptivekq${Q_QUERY}_samples${SAMPLES_PER_LABEL}"; fi
if [[ -n "${DATA_PCAP_DIR:-}${CLASS_LABELS:-}" ]]; then
  read -r -a selected_datasets <<< "$DATASETS"
  if (( ${#selected_datasets[@]} != 1 )); then
    echo "DATA_PCAP_DIR and CLASS_LABELS require a single DATASETS entry" >&2; exit 2
  fi
fi
for dataset in $DATASETS; do
  # Map LEXNet dataset IDs to HyperTor's actual raw PCAP directories
  case "$dataset" in
    sc)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/SC/TOR"
      ;;
    safesurf2025)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/SafeSurf-Darknet-2025/Tor"
      ;;
    tcub)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/darknet-dataset-2020/tor"
      ;;
    cicdarknet)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/ISCX-Tor-NonTor-2017/TOR"
      ;;
    *)
      echo "Unsupported dataset: $dataset" >&2
      exit 2
      ;;
  esac

  class_labels="${CLASS_LABELS:-$(experiment_global_labels "$dataset")}"
  data_pcap_dir="${DATA_PCAP_DIR:-$data_pcap_dir}"

  if [[ ! -d "$data_pcap_dir" ]]; then
    echo "PCAP directory does not exist for dataset '$dataset': $data_pcap_dir" >&2
    echo "Set DATA_ROOT to the directory containing _traces/." >&2
    exit 1
  fi

  for aug in $AUGS; do
    extra=()
    case "$aug" in no_aug) ;; aug) extra+=(--tcp-aug);; *) echo "Invalid AUGS: $aug" >&2; exit 2;; esac
    if [[ -n "${LABEL_MAP:-}" ]]; then
      extra+=(--label-map "$LABEL_MAP")
    elif [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
      extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
    fi
    for seed in $SEEDS; do

      for shot in $SHOTS; do
        output_dir="$RESULT_ROOT/$dataset/${shot}shot/$aug/$split_tag/seed$seed"
        reserve_experiment_output "$output_dir"
        checkpoint="$output_dir/lexnet_source.pt"
        run_logged "$output_dir" "$PYTHON" "$HERE/lexnet_tor.py" \
          --lexnet-root "$LEXNET_ROOT" --hypertor-root "$HYPERTOR_ROOT" \
          --dataset "$dataset" \
          --train-labels "$class_labels" --test-labels "$class_labels" \
          --data-pcap-dir "$data_pcap_dir" \
          --cache-dir "$CACHE_ROOT/$dataset/cache" \
          --train-fraction "$TRAIN_FRACTION" --split-seed "$SPLIT_SEED" \
          --k-shot "$shot" --q-query "$Q_QUERY" --samples-per-label "$SAMPLES_PER_LABEL" \
          --seqlen "$SEQLEN" --packet-limit "$PACKET_LIMIT" --min-flow-packets "$MIN_FLOW_PACKETS" \
          --source-epochs 1000 --source-warm-epochs 5 \
          --source-push-freq 20 --source-push-start 10 \
          --source-push-last-epochs 20 --source-batch-size 1024 \
          --batch-log-every "$BATCH_LOG_EVERY" \
          --joint-lr-step-size 100 --gamma-lr 0.5 --val-every 10 \
          --ft-steps 20 --eval-episodes 1024 --warmup 50 \
          --seed "$seed" --eval-seed 2027 --device cuda:0 \
          --source-checkpoint "$checkpoint" \
          --output-dir "$output_dir" --output-dir-exact \
          "${include_udp_args[@]}" "${extra[@]}" "${adaptive_args[@]}" "$@"
      done
    done
  done
done
