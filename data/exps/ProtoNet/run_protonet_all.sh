#!/usr/bin/env bash
#
# Run in HyperTor + EasyFSL's Python environment.
# One HyperTor PCAP root per dataset. HyperTor's raw SQLite flow cache is reused;
# ProtoNet creates a deterministic class-stratified train/test split by original flow.
# DATA_ROOT must point to the directory containing _traces/.
# Usage:
#   `DATA_ROOT=/data CACHE_ROOT=/data/cache HYPERTOR_ROOT=/workspace/hypertor EASYFSL_ROOT=/workspace/easy-few-shot-learning CUDA_VISIBLE_DEVICES=0 bash run_protonet_all.sh`
#
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/protonet_tor.py"
: "${HYPERTOR_ROOT:=$(cd -- "$HERE/../../.." && pwd)}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${EASYFSL_ROOT:=$HERE}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=./results/protonet}"
: "${DATASETS:=cicdarknet tcub safesurf2025 sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${PYTHON:=python}"
: "${TRAIN_FRACTION:=0.8}"
: "${Q_QUERY:=15}"
: "${SEQLEN:=32}"
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
  echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
: "${PACKET_LIMIT:=$(( SEQLEN > 256 ? SEQLEN : 256 ))}"
: "${EPOCHS:=200}"
: "${EPISODES_PER_EPOCH:=500}"
: "${TASK_NUM:=1}"
: "${LEARNING_RATE:=0.01}"
: "${MOMENTUM:=0.9}"
: "${WEIGHT_DECAY:=0.0005}"
: "${SCHEDULER_MILESTONES:=120 160}"
: "${SCHEDULER_GAMMA:=0.1}"
: "${VAL_EVERY:=$EPISODES_PER_EPOCH}"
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
: "${INCLUDE_UDP:=0}"
: "${PCAP_BACKEND:=darkflow}"
: "${PCAP_DEDUPLICATE:=1}"
: "${IDLE_TIMEOUT:=30}"
: "${ACTIVE_TIMEOUT:=120}"
: "${RECURSIVE:=1}"
: "${LABEL_MAP_ROOT:=}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$HYPERTOR_ROOT:$EASYFSL_ROOT:${PYTHONPATH:-}"
source "$HERE/../_class_policy.sh"
source "$HERE/../_experiment_logging.sh"
ensure_timestamped_result_root
init_experiment_logging "$0" "$@"

# Keep the experiment grid and data split controlled by environment variables
for arg in "$@"; do
  case "${arg%%=*}" in
    --dataset|--samples-per-label|--k-shot|--q-query|--tcp-aug|--seed|--train-labels|--test-labels|--output-dir|--data-pcap-dir|--cache-dir|--train-fraction|--split-seed|--include-udp|--no-include-udp|--pcap-backend|--deduplicate|--no-deduplicate|--active-timeout|--idle-timeout|--seq-len|--seqlen|--packet-limit)
      echo "Use batch environment variables instead of $arg" >&2
      exit 2
      ;;
    --norm)
      echo "This launcher fixes --norm batch; use the Python entrypoint for normalization ablations." >&2
      exit 2
      ;;
  esac
done

if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
  echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
if [[ ! "$PACKET_LIMIT" =~ ^[0-9]+$ || "$PACKET_LIMIT" -lt "$SEQLEN" || "$PACKET_LIMIT" -gt 1024 ]]; then
  echo "PACKET_LIMIT must be between SEQLEN and 1024" >&2; exit 2
fi
if [[ "$INCLUDE_UDP" != 0 && "$INCLUDE_UDP" != 1 ]]; then
  echo "INCLUDE_UDP must be 0 or 1" >&2
  exit 2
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
split_tag="samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_split${SPLIT_SEED}_backend${PCAP_BACKEND}_flowdarkflow_idle${IDLE_TIMEOUT//./p}_active${ACTIVE_TIMEOUT}_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_clean_support_query_val_protonetref_v12_hypertransformer_batch_bn_e${EPOCHS}_ep${EPISODES_PER_EPOCH}_task${TASK_NUM}_lr${LEARNING_RATE//./p}_wd${WEIGHT_DECAY//./p}_mom${MOMENTUM//./p}_ms${SCHEDULER_MILESTONES// /_}_g${SCHEDULER_GAMMA//./p}_seqlen${SEQLEN}_packet${PACKET_LIMIT}"
if [[ "$Q_QUERY" != 15 ]]; then split_tag="${split_tag}_q${Q_QUERY}"; fi
if [[ "$ADAPTIVE_QUERY" == 1 ]]; then split_tag="${split_tag}_adaptivekq${Q_QUERY}_samples${SAMPLES_PER_LABEL}"; fi
if [[ -n "${DATA_PCAP_DIR:-}${CLASS_LABELS:-}" ]]; then
  read -r -a selected_datasets <<< "$DATASETS"
  if (( ${#selected_datasets[@]} != 1 )); then
    echo "DATA_PCAP_DIR and CLASS_LABELS require a single DATASETS entry" >&2; exit 2
  fi
fi
for dataset in $DATASETS; do
  # Same dataset-to-PCAP mapping as run_lexnet_all.sh, run_maml_all.sh,
  # and run_metarocketc_all.sh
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

  for shot in $SHOTS; do
    for aug in $AUGS; do
      extra=()
      case "$aug" in
        no_aug) ;;
        aug) extra+=(--tcp-aug) ;;
        *) echo "Invalid AUGS entry: $aug" >&2; exit 2 ;;
      esac

      if [[ -n "${LABEL_MAP:-}" ]]; then
        extra+=(--label-map "$LABEL_MAP")
      elif [[ -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
        extra+=(--label-map "$LABEL_MAP_ROOT/$dataset.json")
      fi

      for seed in $SEEDS; do
        output_dir="$RESULT_ROOT/$dataset/${shot}shot/$aug/$split_tag/seed$seed"
        reserve_experiment_output "$output_dir"
        run_logged "$output_dir" "$PYTHON" "$SCRIPT" \
          --dataset "$dataset" \
          --train-labels "$class_labels" --test-labels "$class_labels" \
          --data-pcap-dir "$data_pcap_dir" \
          --cache-dir "$CACHE_ROOT/$dataset/cache" \
          --train-fraction "$TRAIN_FRACTION" \
          --split-seed "$SPLIT_SEED" \
          --clean-test \
          --height 3 \
          --seq-len "$SEQLEN" \
          --packet-limit "$PACKET_LIMIT" \
          --k-shot "$shot" \
          --q-query "$Q_QUERY" \
          --samples-per-label "$SAMPLES_PER_LABEL" \
          --channels 64 \
          --norm batch \
          --meta-lr "$LEARNING_RATE" \
          --momentum "$MOMENTUM" \
          --weight-decay "$WEIGHT_DECAY" \
          --task-num "$TASK_NUM" \
          --epochs "$EPOCHS" \
          --episodes-per-epoch "$EPISODES_PER_EPOCH" \
          --scheduler-milestones $SCHEDULER_MILESTONES \
          --scheduler-gamma "$SCHEDULER_GAMMA" \
          --val-every "$VAL_EVERY" \
          --eval-episodes 1024 \
          --warmup 50 \
          --seed "$seed" \
          --eval-seed 2027 \
          --device cuda:0 \
          --output-dir "$output_dir" --output-dir-exact \
          "${include_udp_args[@]}" "${extra[@]}" "${adaptive_args[@]}" "$@"
      done
    done
  done
done
