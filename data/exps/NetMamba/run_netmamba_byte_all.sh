#!/usr/bin/env bash
#
# Run the adapter/model process in the dedicated `netmamba` pyenv environment.
# One PCAP root per dataset. HyperTor supplies the shared raw Flow IDs and the
# deterministic class-stratified 80/20 split; NetMamba encodes only Test flows
# into its native 1600-byte representation and performs episode-level FT.
#
# DATA_ROOT must point to the directory containing _traces/.
# Usage:
#   `DATA_ROOT=/workspace/hypertor/data HYPERTOR_ROOT=/workspace/hypertor NETMAMBA_ROOT=/workspace/NetMamba NETMAMBA_PYTHON="$(pyenv root)/versions/netmamba/bin/python" CHECKPOINT=/workspace/NetMamba/checkpoints/pre-train.pth CACHE_ROOT=/data/cache CUDA_VISIBLE_DEVICES=0 bash run_netmamba_byte_all.sh`
#
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${NETMAMBA_ROOT:=$HERE}"
: "${HYPERTOR_ROOT:=$(cd -- "$HERE/../../.." && pwd)}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${RESULT_ROOT:=./results/netmamba}"
: "${CACHE_ROOT:=$DATA_ROOT}"
if [[ -f "$NETMAMBA_ROOT/pre-train.pth" ]]; then
  : "${CHECKPOINT:=$NETMAMBA_ROOT/pre-train.pth}"
else
  : "${CHECKPOINT:=$NETMAMBA_ROOT/checkpoints/pre-train.pth}"
fi
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${NETMAMBA_PYTHON:=${PYENV_ROOT:-$HOME/.pyenv}/versions/netmamba/bin/python}"
if ! command -v "$NETMAMBA_PYTHON" >/dev/null 2>&1; then
  echo "NetMamba interpreter not found or not executable: $NETMAMBA_PYTHON; set NETMAMBA_PYTHON or configure pyenv netmamba." >&2
  exit 1
fi
PYTHON="$NETMAMBA_PYTHON" # Preserve the historical variable used below.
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
if [[ ! "$Q_QUERY" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_QUERY must be a positive integer" >&2; exit 2
fi
: "${SPLIT_SEED:=2026}"
: "${INCLUDE_UDP:=0}"
PCAP_BACKEND=darkflow
: "${PCAP_DEDUPLICATE:=1}"
: "${IDLE_TIMEOUT:=30}"
: "${ACTIVE_TIMEOUT:=120}"
: "${SAMPLES_PER_LABEL:=0}"
: "${MIN_FLOW_PACKETS:=5}"
: "${PCAP_SAMPLING_SEED:=2026}"
: "${RECURSIVE:=1}"
: "${LABEL_MAP_ROOT:=}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$NETMAMBA_ROOT:$HYPERTOR_ROOT:${PYTHONPATH:-}"
source "$HERE/../_class_policy.sh"
source "$HERE/../_experiment_logging.sh"
ensure_timestamped_result_root
init_experiment_logging "$0" "$@"

SCRIPT="$HERE/netmamba_byte_tor.py"

if [[ ! -d "$NETMAMBA_ROOT" ]]; then
  echo "NETMAMBA_ROOT does not exist: $NETMAMBA_ROOT" >&2
  exit 1
fi
if [[ ! -f "$HYPERTOR_ROOT/hypertor/core/pcap_cache.py" ]]; then
  echo "HYPERTOR_ROOT is not a HyperTor checkout: $HYPERTOR_ROOT" >&2
  exit 1
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "NetMamba checkpoint does not exist: $CHECKPOINT" >&2
  exit 1
fi

# A ZIP/checkout may contain only a Git LFS pointer, not model weights.
if head -c 42 -- "$CHECKPOINT" | grep -aqxF "version https://git-lfs.github.com/spec/v1"; then
    echo "Checkpoint is a Git LFS pointer, not weights: $CHECKPOINT; fetch the real checkpoint first." >&2
    exit 1
fi

# These options define the shared dataset/split and must not be overridden
# globally. Change their environment variables above instead
for arg in "$@"; do
  case "${arg%%=*}" in
    --dataset|--k-shot|--q-query|--seed|--output-dir|--data-pcap-dir|--pcap-dir|\
    --cache-dir|--train-fraction|--split-seed|--samples-per-label|\
    --min-flow-packets|--min-packets|--pcap-sampling-seed|--include-udp|--no-include-udp|--pcap-backend|--deduplicate|--no-deduplicate|--active-timeout|--idle-timeout|\
    --hypertor-root|--netmamba-root|--checkpoint|--checkpoint-sha256|\
    --tcp-aug|--clean-test|--train-steps|--labels)
      echo "Do not pass loop/split-controlled option globally: $arg" >&2
      echo "Use DATASETS/SHOTS/SEEDS and the corresponding environment variables." >&2
      exit 2
      ;;
  esac
done

if [[ "$INCLUDE_UDP" != 0 && "$INCLUDE_UDP" != 1 ]]; then echo "INCLUDE_UDP must be 0 or 1" >&2; exit 2; fi
include_udp_args=()
if [[ "$INCLUDE_UDP" == 1 ]]; then include_udp_args+=(--include-udp); else include_udp_args+=(--no-include-udp); fi
case "$PCAP_BACKEND" in
  darkflow) ;;
  *) echo "Invalid PCAP_BACKEND" >&2; exit 2;;
esac
case "$PCAP_DEDUPLICATE" in 0) include_udp_args+=(--no-deduplicate);; 1) include_udp_args+=(--deduplicate);; *) echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2;; esac
case "$RECURSIVE" in
  0) include_udp_args+=(--no-recursive);;
  1) include_udp_args+=(--recursive);;
  *) echo "RECURSIVE must be 0 or 1" >&2; exit 2;;
esac
include_udp_args+=(--idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT")
split_tag="samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_split${SPLIT_SEED}_backend${PCAP_BACKEND}_flowdarkflow_idle${IDLE_TIMEOUT//./p}_active${ACTIVE_TIMEOUT}_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_heldout_val_v10_nominal"
if [[ "$Q_QUERY" != 15 ]]; then split_tag="${split_tag}_q${Q_QUERY}"; fi
if [[ "$ADAPTIVE_QUERY" == 1 ]]; then split_tag="${split_tag}_adaptivekq${Q_QUERY}_samples${SAMPLES_PER_LABEL}"; fi

if [[ -n "${DATA_PCAP_DIR:-}${CLASS_LABELS:-}" ]]; then
  read -r -a selected_datasets <<< "$DATASETS"
  if (( ${#selected_datasets[@]} != 1 )); then
    echo "DATA_PCAP_DIR and CLASS_LABELS require a single DATASETS entry" >&2; exit 2
  fi
fi
for dataset in $DATASETS; do
  # Same mapping as LEXNet, MAML, MeTaRockETC and ProtoNet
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

  extra=()
  if [[ -n "${LABEL_MAP:-}" ]]; then
    extra+=(--label-map "$LABEL_MAP")
  elif [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
    extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
  fi

  for shot in $SHOTS; do
    for seed in $SEEDS; do
      output_dir="$RESULT_ROOT/$dataset/${shot}shot/no_aug/$split_tag/seed$seed"
      reserve_experiment_output "$output_dir"
      run_logged "$output_dir" "$PYTHON" "$SCRIPT" \
        --netmamba-root "$NETMAMBA_ROOT" \
        --hypertor-root "$HYPERTOR_ROOT" \
        --dataset "$dataset" \
        --labels "$class_labels" \
        --data-pcap-dir "$data_pcap_dir" \
        --cache-dir "$CACHE_ROOT/$dataset/cache" \
        --train-fraction "$TRAIN_FRACTION" \
        --split-seed "$SPLIT_SEED" \
        --samples-per-label "$SAMPLES_PER_LABEL" \
        --min-flow-packets "$MIN_FLOW_PACKETS" \
        --pcap-sampling-seed "$PCAP_SAMPLING_SEED" \
        "${include_udp_args[@]}" \
        --packet-limit 256 \
        --checkpoint "$CHECKPOINT" \
        --k-shot "$shot" \
        --q-query "$Q_QUERY" \
        --ft-steps 20 \
        --ft-lr 0.0005 \
        --ft-batch-size 16 \
        --eval-episodes 1024 \
        --warmup 50 \
        --seed "$seed" \
        --eval-seed 2027 \
        --device cuda:0 \
        --output-dir "$output_dir" --output-dir-exact \
        "${extra[@]}" "${adaptive_args[@]}" "$@"
    done
  done
done
