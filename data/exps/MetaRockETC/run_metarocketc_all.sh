#!/usr/bin/env bash
#
# Run in HyperTor + MeTaRockETC's Python environment.
# One HyperTor PCAP root per dataset. HyperTor's raw SQLite flow cache is reused;
# MeTaRockETC creates a deterministic class-stratified train/test split by original flow.
# DATA_ROOT must point to the directory containing _traces/.
# Usage:
#   `DATA_ROOT=/data CACHE_ROOT=/data/cache HYPERTOR_ROOT=/workspace/hypertor METAROCKETC_ROOT=/workspace/MeTaRockETC CUDA_VISIBLE_DEVICES=0 bash run_metarocketc_all.sh`
#
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/metarocketc_tor.py"
: "${DATA_ROOT:=/data}"
: "${HYPERTOR_ROOT:=/workspace/hypertor}"
: "${METAROCKETC_ROOT:=/workspace/MeTaRockETC}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=./results/metarocketc}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${PYTHON:=python}"
: "${NUMBA_THREADS:=4}"
: "${TRAIN_FRACTION:=0.8}"
: "${Q_QUERY:=15}"
if [[ ! "$Q_QUERY" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_QUERY must be a positive integer" >&2; exit 2
fi
: "${SAMPLES_PER_LABEL:=200}"
: "${SPLIT_SEED:=2026}"
: "${INCLUDE_UDP:=1}"
: "${PCAP_FLOW_MODE:=cicflowmeter}"
: "${PCAP_DEDUPLICATE:=0}"
: "${IDLE_TIMEOUT:=240}"
: "${LABEL_MAP_ROOT:=}"
export CUDA_VISIBLE_DEVICES
export NUMBA_NUM_THREADS="$NUMBA_THREADS"
export PYTHONPATH="$HYPERTOR_ROOT:$METAROCKETC_ROOT:${PYTHONPATH:-}"
source "$HERE/../_class_policy.sh"
source "$HERE/../_experiment_logging.sh"
init_experiment_logging "$0" "$@"

# Keep the experiment grid controlled by environment variables
for arg in "$@"; do
  case "${arg%%=*}" in
    --dataset|--samples-per-label|--k-shot|--q-query|--tcp-aug|--seed|--train-labels|--test-labels|--output-dir|--data-pcap-dir|--cache-dir|--train-fraction|--split-seed|--include-udp|--no-include-udp|--pcap-flow-mode|--deduplicate|--no-deduplicate|--idle-timeout)
      echo "Use batch environment variables instead of $arg" >&2
      exit 2
      ;;
  esac
done

if [[ "$INCLUDE_UDP" != 0 && "$INCLUDE_UDP" != 1 ]]; then
  echo "INCLUDE_UDP must be 0 or 1" >&2
  exit 2
fi
include_udp_args=()
if [[ "$INCLUDE_UDP" == 1 ]]; then include_udp_args+=(--include-udp); else include_udp_args+=(--no-include-udp); fi
case "$PCAP_FLOW_MODE" in cicflowmeter|legacy) ;; *) echo "Invalid PCAP_FLOW_MODE" >&2; exit 2;; esac
case "$PCAP_DEDUPLICATE" in 0) include_udp_args+=(--no-deduplicate);; 1) include_udp_args+=(--deduplicate);; *) echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2;; esac
include_udp_args+=(--pcap-flow-mode "$PCAP_FLOW_MODE" --idle-timeout "$IDLE_TIMEOUT")
split_tag="samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_split${SPLIT_SEED}_flow${PCAP_FLOW_MODE}_idle${IDLE_TIMEOUT//./p}_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_clean_support_query_val_v4"
if [[ "$Q_QUERY" != 15 ]]; then split_tag="${split_tag}_q${Q_QUERY}"; fi
for dataset in $DATASETS; do
  # Same dataset-to-PCAP mapping as run_lexnet_all.sh and run_maml_all.sh
  case "$dataset" in
    sc)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/SC/TOR"
      ;;
    safesurf2025)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/SafeSurf-Darknet-2025/Tor"
      ;;
    tcub)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/ISCX-Tor-NonTor-2017/Tor"
      ;;
    cicdarknet)
      data_pcap_dir="$DATA_ROOT/_traces/_raw/darknet-dataset-2020/tor"
      ;;
    *)
      echo "Unsupported dataset: $dataset" >&2
      exit 2
      ;;
  esac

  class_labels="$(experiment_global_labels "$dataset")"

  if [[ ! -d "$data_pcap_dir" ]]; then
    echo "PCAP directory does not exist for dataset '$dataset': $data_pcap_dir" >&2
    echo "Set DATA_ROOT to the directory containing _traces/." >&2
    exit 1
  fi

  for shot in $SHOTS; do
    for aug in $AUGS; do
      extra=()
      case "$aug" in
        no_aug) ;;
        aug) extra+=(--tcp-aug) ;;
        *) echo "Invalid AUGS entry: $aug" >&2; exit 2 ;;
      esac

      if [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
        extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
      fi

      for seed in $SEEDS; do
        output_dir="$RESULT_ROOT/$dataset/${shot}shot/$aug/$split_tag/seed$seed"
        run_logged "$output_dir" "$PYTHON" "$SCRIPT" \
          --dataset "$dataset" \
          --train-labels "$class_labels" --test-labels "$class_labels" \
          --data-pcap-dir "$data_pcap_dir" \
          --cache-dir "$CACHE_ROOT/$dataset/cache" \
          --train-fraction "$TRAIN_FRACTION" \
          --split-seed "$SPLIT_SEED" \
          --clean-test \
          --height 3 \
          --seq-len 30 \
          --k-shot "$shot" \
          --q-query "$Q_QUERY" \
          --samples-per-label "$SAMPLES_PER_LABEL" \
          --channels 64 \
          --num-stages 2 \
          --num-features 50000 \
          --inner-steps 5 \
          --inner-lr 0.01 \
          --meta-lr 0.001 \
          --task-num 4 \
          --train-steps 10000 \
          --eval-episodes 1024 \
          --warmup 50 \
          --seed "$seed" \
          --eval-seed 2027 \
          --numba-threads "$NUMBA_THREADS" \
          --device cuda:0 \
          --output-dir "$output_dir" \
          "${include_udp_args[@]}" "${extra[@]}" "$@"
      done
    done
  done
done
