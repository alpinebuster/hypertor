#!/usr/bin/env bash
# Standard supervised baselines: no few-shot episodes and no test-time adaptation.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$HERE/../../.." && pwd)"

: "${HYPERTOR_ROOT:=$PROJECT_ROOT}"
: "${LEXNET_ADAPTER_ROOT:=$HYPERTOR_ROOT/data/exps/LEXNet}"
: "${LEXNET_ROOT:=$LEXNET_ADAPTER_ROOT}"
: "${NETMAMBA_ADAPTER_ROOT:=$HYPERTOR_ROOT/data/exps/NetMamba}"
: "${NETMAMBA_ROOT:=$NETMAMBA_ADAPTER_ROOT}"
: "${NETMAMBAPLUS_ADAPTER_ROOT:=$HYPERTOR_ROOT/data/exps/NetMambaPlus}"
: "${NETMAMBAPLUS_ROOT:=$NETMAMBAPLUS_ADAPTER_ROOT}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=./results/supervised_baselines}"
: "${METHODS:=lexnet netmamba netmambaplus}"
: "${DATASETS:=sc}"
: "${SEEDS:=2026}"
: "${HYPERTOR_PYTHON:=python}"
: "${LEXNET_PYTHON:=$HYPERTOR_PYTHON}"
: "${NETMAMBA_PYTHON:=python}"
: "${NETMAMBAPLUS_PYTHON:=python}"
: "${CUDA_VISIBLE_DEVICES:=0}"

: "${TRAIN_FRACTION:=0.8}"
: "${VAL_FRACTION:=0.1}"
: "${SPLIT_SEED:=2026}"
: "${SAMPLES_PER_LABEL:=0}"
: "${PCAP_SAMPLING_SEED:=2026}"
: "${MIN_FLOW_PACKETS:=5}"
: "${PACKET_LIMIT:=256}"
: "${SEQLEN:=}"
: "${LEXNET_SEQLEN:=${SEQLEN:-20}}"
: "${NETMAMBAPLUS_SEQLEN:=${SEQLEN:-20}}"
: "${LEXNET_PACKET_LIMIT:=$PACKET_LIMIT}"
if [[ ! "$PACKET_LIMIT" =~ ^[0-9]+$ || "$PACKET_LIMIT" -lt 16 || "$PACKET_LIMIT" -gt 1024 ]]; then
  echo "PACKET_LIMIT must be an integer in 16..1024" >&2; exit 2
fi
: "${LEXNET_MIN_FLOW_PACKETS:=16}"
: "${IDLE_TIMEOUT:=120}"
: "${ACTIVE_TIMEOUT:=3600}"
: "${INCLUDE_UDP:=0}"
: "${PCAP_BACKEND:=darkflow}"
: "${PCAP_DEDUPLICATE:=1}"
: "${RECURSIVE:=1}"
: "${FINGERPRINT:=stat}"
: "${LABEL_MAP_ROOT:=}"
: "${SIZE_KEY:=signed_sizes}"
: "${DEBIAS:=zero_ip_port}"
: "${REBUILD_CACHE:=0}"

: "${LEXNET_DEVICE:=cuda:0}"
: "${LEXNET_EPOCHS:=1000}"
: "${LEXNET_BATCH_SIZE:=1024}"
: "${LEXNET_VAL_EVERY:=1}"
: "${LEXNET_VAL_PATIENCE:=0}"
: "${LEXNET_WARM_EPOCHS:=5}"
: "${LEXNET_PUSH_FREQ:=20}"
: "${LEXNET_PUSH_START:=10}"
: "${LEXNET_PUSH_LAST_EPOCHS:=20}"
: "${LEXNET_MAX_PROTOTYPES:=0}"

: "${NETMAMBA_CHECKPOINT:=}"
: "${NETMAMBA_EPOCHS:=120}"
: "${NETMAMBA_BATCH_SIZE:=128}"
: "${NETMAMBA_BLR:=0.002}"

: "${NETMAMBAPLUS_CHECKPOINT:=}"
: "${NETMAMBAPLUS_EPOCHS:=120}"
: "${NETMAMBAPLUS_BATCH_SIZE:=128}"
: "${NETMAMBAPLUS_BLR:=0.002}"

export CUDA_VISIBLE_DEVICES
source "$HERE/../_class_policy.sh"
source "$HERE/../_experiment_logging.sh"
ensure_timestamped_result_root
requested_min_flow_packets="${MIN_FLOW_PACKETS:-5}"
requested_seqlen="${SEQLEN:-}"
requested_packet_limit="${PACKET_LIMIT:-}"
: "${PCAP_BACKEND:=darkflow}"
if [[ "$PCAP_BACKEND" != "darkflow" ]]; then
  echo "Supervised flow extraction is fixed to DarkFlow; PCAP_BACKEND must be darkflow." >&2
  exit 2
fi
init_experiment_logging "$0" "$@"

want_method() {
  [[ " $METHODS " == *" $1 "* ]]
}

for pair in "LEXNET_SEQLEN:$LEXNET_SEQLEN" "NETMAMBAPLUS_SEQLEN:$NETMAMBAPLUS_SEQLEN"; do
  name="${pair%%:*}"; value="${pair#*:}"
  if [[ ! "$value" =~ ^[0-9]+$ || "$value" -lt 16 || "$value" -gt 1024 ]]; then
    echo "$name must be an integer in 16..1024" >&2; exit 2
  fi
done
if want_method netmambaplus && (( PACKET_LIMIT < NETMAMBAPLUS_SEQLEN )); then
  echo "Raising PACKET_LIMIT=$PACKET_LIMIT to NETMAMBAPLUS_SEQLEN=$NETMAMBAPLUS_SEQLEN" >&2
  PACKET_LIMIT="$NETMAMBAPLUS_SEQLEN"
fi

label_count() {
  local spec="$1" token lo hi count=0
  IFS=',' read -r -a tokens <<< "$spec"
  for token in "${tokens[@]}"; do
    if [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      lo="${BASH_REMATCH[1]}"
      hi="${BASH_REMATCH[2]}"
      (( hi >= lo )) || return 2
      count=$((count + hi - lo + 1))
    elif [[ "$token" =~ ^[0-9]+$ ]]; then
      count=$((count + 1))
    else
      echo "Invalid CLASS_LABELS token: $token" >&2
      return 2
    fi
  done
  printf '%s' "$count"
}

if [[ -n "${DATA_PCAP_DIR:-}${CLASS_LABELS:-}" ]]; then
  read -r -a selected_datasets <<< "$DATASETS"
  if (( ${#selected_datasets[@]} != 1 )); then
    echo "DATA_PCAP_DIR and CLASS_LABELS require a single DATASETS entry" >&2
    exit 2
  fi
fi

case "$INCLUDE_UDP" in
  0) include_udp_args=(--no-include-udp) ;;
  1) include_udp_args=(--include-udp) ;;
  *) echo "INCLUDE_UDP must be 0 or 1" >&2; exit 2 ;;
esac
if [[ ! "$LEXNET_SEQLEN" =~ ^[0-9]+$ || "$LEXNET_SEQLEN" -lt 16 || "$LEXNET_SEQLEN" -gt 1024 ]]; then
  echo "LEXNET_SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
if [[ ! "$LEXNET_PACKET_LIMIT" =~ ^[0-9]+$ ]]; then
  echo "LEXNET_PACKET_LIMIT must be an integer" >&2; exit 2
fi
if (( LEXNET_PACKET_LIMIT < LEXNET_SEQLEN )); then
  echo "Raising LEXNET_PACKET_LIMIT=$LEXNET_PACKET_LIMIT to LEXNET_SEQLEN=$LEXNET_SEQLEN" >&2
  LEXNET_PACKET_LIMIT="$LEXNET_SEQLEN"
fi
if (( LEXNET_PACKET_LIMIT > 1024 )); then
  echo "LEXNET_PACKET_LIMIT must be <= 1024" >&2; exit 2
fi
if want_method lexnet && (( LEXNET_MIN_FLOW_PACKETS < 16 || LEXNET_MIN_FLOW_PACKETS > LEXNET_SEQLEN )); then
  echo "LEXNET_MIN_FLOW_PACKETS must be between 16 and LEXNET_SEQLEN" >&2; exit 2
fi
case "$PCAP_DEDUPLICATE" in
  0) dedup_args=(--no-deduplicate) ;;
  1) dedup_args=(--deduplicate) ;;
  *) echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2 ;;
esac
case "$RECURSIVE" in
  0) recursive_args=(--no-recursive) ;;
  1) recursive_args=(--recursive) ;;
  *) echo "RECURSIVE must be 0 or 1" >&2; exit 2 ;;
esac
case "$PCAP_BACKEND" in
  darkflow) ;;
  *) echo "Invalid PCAP_BACKEND" >&2; exit 2;;
esac

if want_method netmamba; then
  if [[ -z "$NETMAMBA_CHECKPOINT" ]]; then
    if [[ -f "$NETMAMBA_ROOT/checkpoints/pre-train.pth" ]]; then
      NETMAMBA_CHECKPOINT="$NETMAMBA_ROOT/checkpoints/pre-train.pth"
    elif [[ -f "$NETMAMBA_ROOT/pre-train.pth" ]]; then
      NETMAMBA_CHECKPOINT="$NETMAMBA_ROOT/pre-train.pth"
    else
      echo "NetMamba checkpoint not found; set NETMAMBA_CHECKPOINT." >&2
      exit 1
    fi
  fi
  [[ -f "$NETMAMBA_CHECKPOINT" ]] || { echo "Missing checkpoint: $NETMAMBA_CHECKPOINT" >&2; exit 1; }
fi

if want_method netmambaplus; then
  if [[ -z "$NETMAMBAPLUS_CHECKPOINT" ]]; then
    if [[ -f "$NETMAMBAPLUS_ROOT/fuse3_mamba_pretrain.pth" ]]; then
      NETMAMBAPLUS_CHECKPOINT="$NETMAMBAPLUS_ROOT/fuse3_mamba_pretrain.pth"
    elif [[ -f "$NETMAMBAPLUS_ROOT/checkpoints/fuse3_mamba_pretrain.pth" ]]; then
      NETMAMBAPLUS_CHECKPOINT="$NETMAMBAPLUS_ROOT/checkpoints/fuse3_mamba_pretrain.pth"
    else
      echo "NetMamba+ checkpoint not found; set NETMAMBAPLUS_CHECKPOINT." >&2
      exit 1
    fi
  fi
  [[ -f "$NETMAMBAPLUS_CHECKPOINT" ]] || { echo "Missing checkpoint: $NETMAMBAPLUS_CHECKPOINT" >&2; exit 1; }
fi

[[ -f "$HYPERTOR_ROOT/hypertor/core/pcap_cache.py" ]] || {
  echo "Not a HyperTor checkout: $HYPERTOR_ROOT" >&2; exit 1;
}
if want_method lexnet; then
  [[ -f "$LEXNET_ADAPTER_ROOT/lexnet_tor.py" ]] || {
    echo "LEXNet adapter missing: $LEXNET_ADAPTER_ROOT/lexnet_tor.py" >&2; exit 1;
  }
  [[ -f "$LEXNET_ROOT/utils/model_loading.py" ]] || {
    echo "LEXNet source tree missing: $LEXNET_ROOT/utils/model_loading.py" >&2; exit 1;
  }
fi
if want_method netmamba; then
  [[ -f "$NETMAMBA_ADAPTER_ROOT/netmamba_byte_tor.py" ]] || {
    echo "NetMamba HyperTor adapter missing: $NETMAMBA_ADAPTER_ROOT/netmamba_byte_tor.py" >&2; exit 1;
  }
  [[ -f "$NETMAMBA_ROOT/src/fine-tune.py" ]] || {
    echo "NetMamba fine-tune.py missing: $NETMAMBA_ROOT/src/fine-tune.py" >&2; exit 1;
  }
  [[ -f "$NETMAMBA_ROOT/src/models_net_mamba.py" && -f "$NETMAMBA_ROOT/dataset/dataset_common.py" ]] || {
    echo "NetMamba source tree is incomplete: $NETMAMBA_ROOT" >&2; exit 1;
  }
fi
if want_method netmambaplus; then
  [[ -f "$NETMAMBAPLUS_ADAPTER_ROOT/prepare_netmambaplus_tor.py" ]] || {
    echo "NetMamba+ HyperTor adapter missing: $NETMAMBAPLUS_ADAPTER_ROOT/prepare_netmambaplus_tor.py" >&2; exit 1;
  }
  [[ -f "$NETMAMBAPLUS_ROOT/src/fine-tune.py" ]] || {
    echo "NetMamba+ fine-tune.py missing: $NETMAMBAPLUS_ROOT/src/fine-tune.py" >&2; exit 1;
  }
  [[ -f "$NETMAMBAPLUS_ROOT/dataset_scripts/dataset_mm_bi_common.py" && -f "$NETMAMBAPLUS_ROOT/src/util/loader_model.py" ]] || {
    echo "NetMamba+ source tree is incomplete: $NETMAMBAPLUS_ROOT" >&2; exit 1;
  }
fi

for dataset in $DATASETS; do
  case "$dataset" in
    sc) data_pcap_dir="$DATA_ROOT/_traces/_raw/SC/TOR" ;;
    safesurf2025) data_pcap_dir="$DATA_ROOT/_traces/_raw/SafeSurf-Darknet-2025/Tor" ;;
    tcub) data_pcap_dir="$DATA_ROOT/_traces/_raw/darknet-dataset-2020/tor" ;;
    cicdarknet) data_pcap_dir="$DATA_ROOT/_traces/_raw/ISCX-Tor-NonTor-2017/Tor" ;;
    *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
  esac

  class_labels="${CLASS_LABELS:-$(experiment_global_labels "$dataset")}"
  data_pcap_dir="${DATA_PCAP_DIR:-$data_pcap_dir}"
  [[ -d "$data_pcap_dir" ]] || {
    echo "PCAP directory missing for $dataset: $data_pcap_dir" >&2
    echo "Set DATA_ROOT or DATA_PCAP_DIR." >&2
    exit 1
  }
  nb_classes="$(label_count "$class_labels")"

  label_map="${LABEL_MAP:-}"
  if [[ -z "$label_map" && -n "$LABEL_MAP_ROOT" && -f "$LABEL_MAP_ROOT/$dataset.json" ]]; then
    label_map="$LABEL_MAP_ROOT/$dataset.json"
  fi
  label_map_args=()
  if [[ -n "$label_map" ]]; then label_map_args+=(--label-map "$label_map"); fi

  class_tag="${class_labels//,/+}"
  class_tag="${class_tag//-/_}"
  split_tag="labels${class_tag}_samples${SAMPLES_PER_LABEL}_train${TRAIN_FRACTION//./p}_val${VAL_FRACTION//./p}_split${SPLIT_SEED}_minflow${MIN_FLOW_PACKETS}_packet${PACKET_LIMIT}_pcapseed${PCAP_SAMPLING_SEED}_backend${PCAP_BACKEND}_flowdarkflow_idle${IDLE_TIMEOUT//./p}_active${ACTIVE_TIMEOUT}_udp${INCLUDE_UDP}_dedup${PCAP_DEDUPLICATE}_rec${RECURSIVE}_fp${FINGERPRINT}_size${SIZE_KEY}_debias${DEBIAS}_supervised_v6"

  echo
  echo "========== dataset=$dataset labels=$class_labels classes=$nb_classes =========="

  if want_method lexnet; then
    lexnet_split_tag="${split_tag}_lexminflow${LEXNET_MIN_FLOW_PACKETS}_seqlen${LEXNET_SEQLEN}_packet${LEXNET_PACKET_LIMIT}"
    for seed in $SEEDS; do
      out="$RESULT_ROOT/$dataset/lexnet/$lexnet_split_tag/epochs${LEXNET_EPOCHS}_batch${LEXNET_BATCH_SIZE}_warm${LEXNET_WARM_EPOCHS}_push${LEXNET_PUSH_FREQ}_head${LEXNET_PUSH_LAST_EPOCHS}_ve${LEXNET_VAL_EVERY}_pat${LEXNET_VAL_PATIENCE}/seed$seed"
      run_logged "$out" env \
        "PYTHONPATH=$LEXNET_ROOT:$HYPERTOR_ROOT:${PYTHONPATH:-}" \
        "$LEXNET_PYTHON" "$HERE/lexnet_supervised.py" \
        --lexnet-root "$LEXNET_ROOT" \
        --lexnet-adapter-root "$LEXNET_ADAPTER_ROOT" \
        --hypertor-root "$HYPERTOR_ROOT" \
        --dataset "$dataset" \
        --labels "$class_labels" \
        --data-pcap-dir "$data_pcap_dir" \
        --cache-dir "$CACHE_ROOT/$dataset/cache" \
        --train-fraction "$TRAIN_FRACTION" \
        --val-fraction "$VAL_FRACTION" \
        --split-seed "$SPLIT_SEED" \
        --samples-per-label "$SAMPLES_PER_LABEL" \
        --min-flow-packets "$LEXNET_MIN_FLOW_PACKETS" \
        --data-seed "$PCAP_SAMPLING_SEED" \
        --seqlen "$LEXNET_SEQLEN" \
        --packet-limit "$LEXNET_PACKET_LIMIT" \
        --idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT" \
        --pcap-backend "$PCAP_BACKEND" \
        "${include_udp_args[@]}" "${dedup_args[@]}" "${recursive_args[@]}" \
        "${label_map_args[@]}" \
        --epochs "$LEXNET_EPOCHS" \
        --batch-size "$LEXNET_BATCH_SIZE" \
        --warm-epochs "$LEXNET_WARM_EPOCHS" \
        --push-freq "$LEXNET_PUSH_FREQ" \
        --push-start "$LEXNET_PUSH_START" \
        --push-last-epochs "$LEXNET_PUSH_LAST_EPOCHS" \
        --max-prototypes "$LEXNET_MAX_PROTOTYPES" \
        --val-every "$LEXNET_VAL_EVERY" \
        --val-patience "$LEXNET_VAL_PATIENCE" \
        --seed "$seed" \
        --device "$LEXNET_DEVICE" \
        --output-dir "$out"
    done
  fi

  if want_method netmamba; then
    byte_split_tag="${split_tag}_bytebackendscapy"
    data_dir="$RESULT_ROOT/_data/netmamba/$dataset/$byte_split_tag"
    prep_work_dir="$RESULT_ROOT/_work/prepare/netmamba/$dataset/$byte_split_tag"
    rebuild_args=()
    if [[ "$REBUILD_CACHE" == 1 ]]; then rebuild_args+=(--rebuild-cache); fi
    run_logged "$prep_work_dir" env \
      "PYTHONPATH=$NETMAMBA_ROOT:$NETMAMBA_ROOT/src:$HYPERTOR_ROOT:${PYTHONPATH:-}" \
      "$NETMAMBA_PYTHON" "$HERE/prepare_netmamba_supervised.py" \
      --netmamba-root "$NETMAMBA_ROOT" \
      --netmamba-adapter-root "$NETMAMBA_ADAPTER_ROOT" \
      --hypertor-root "$HYPERTOR_ROOT" \
      --dataset "$dataset" \
      --labels "$class_labels" \
      --data-pcap-dir "$data_pcap_dir" \
      --cache-dir "$CACHE_ROOT/$dataset/cache" \
      --output-dir "$data_dir" \
      --train-fraction "$TRAIN_FRACTION" \
      --val-fraction "$VAL_FRACTION" \
      --split-seed "$SPLIT_SEED" \
      --samples-per-label "$SAMPLES_PER_LABEL" \
      --min-flow-packets "$MIN_FLOW_PACKETS" \
      --pcap-sampling-seed "$PCAP_SAMPLING_SEED" \
      --packet-limit "$PACKET_LIMIT" \
      --idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT" \
      --fingerprint "$FINGERPRINT" \
      "${include_udp_args[@]}" "${dedup_args[@]}" "${recursive_args[@]}" \
      "${label_map_args[@]}" "${rebuild_args[@]}"

    for seed in $SEEDS; do
      out="$RESULT_ROOT/$dataset/netmamba/$byte_split_tag/seed$seed"
      run_logged "$out" env \
        "PYTHONPATH=$NETMAMBA_ROOT:$NETMAMBA_ROOT/src:$HYPERTOR_ROOT:${PYTHONPATH:-}" \
        "$NETMAMBA_PYTHON" "$NETMAMBA_ROOT/src/fine-tune.py" \
        --model net_mamba_classifier \
        --input_size 40 \
        --byte_length 1600 \
        --nb_classes "$nb_classes" \
        --finetune "$NETMAMBA_CHECKPOINT" \
        --data_path "$data_dir" \
        --output_dir "$out" \
        --log_dir "$out" \
        --batch_size "$NETMAMBA_BATCH_SIZE" \
        --epochs "$NETMAMBA_EPOCHS" \
        --blr "$NETMAMBA_BLR" \
        --layer_decay 0.75 \
        --weight_decay 0.05 \
        --warmup_epochs 20 \
        --smoothing 0.1 \
        --num_workers 8 \
        --seed "$seed" \
        --device cuda \
        --no_amp
      run_logged "$out/eval" env \
        "PYTHONPATH=$NETMAMBA_ROOT:$NETMAMBA_ROOT/src:$HYPERTOR_ROOT:${PYTHONPATH:-}" \
        "$NETMAMBA_PYTHON" "$HERE/eval_netmamba_supervised.py" \
        --netmamba-root "$NETMAMBA_ROOT" \
        --data-dir "$data_dir" \
        --output-dir "$out" \
        --nb-classes "$nb_classes" \
        --batch-size "$NETMAMBA_BATCH_SIZE" \
        --device cuda
    done
  fi

  if want_method netmambaplus; then
    plus_split_tag="${split_tag}_netmambaplus_bibyte10x160_seqlen${NETMAMBAPLUS_SEQLEN}_packet${PACKET_LIMIT}_v1"
    if [[ "$PCAP_BACKEND" == darkflow ]]; then plus_split_tag="${plus_split_tag}_seqdarkflow_v5"; fi
    data_dir="$RESULT_ROOT/_data/netmambaplus/$dataset/$plus_split_tag"
    prep_work_dir="$RESULT_ROOT/_work/prepare/netmambaplus/$dataset/$plus_split_tag"
    rebuild_args=()
    if [[ "$REBUILD_CACHE" == 1 ]]; then rebuild_args+=(--rebuild-cache); fi
    run_logged "$prep_work_dir" env \
      "PYTHONPATH=$HYPERTOR_ROOT:$NETMAMBAPLUS_ROOT:$NETMAMBAPLUS_ROOT/src:${PYTHONPATH:-}" \
      "$HYPERTOR_PYTHON" "$HERE/prepare_netmambaplus_supervised.py" \
      --netmambaplus-root "$NETMAMBAPLUS_ROOT" \
      --netmambaplus-adapter-root "$NETMAMBAPLUS_ADAPTER_ROOT" \
      --hypertor-root "$HYPERTOR_ROOT" \
      --dataset "$dataset" \
      --labels "$class_labels" \
      --data-pcap-dir "$data_pcap_dir" \
      --cache-dir "$CACHE_ROOT/$dataset/cache" \
      --output-dir "$data_dir" \
      --train-fraction "$TRAIN_FRACTION" \
      --val-fraction "$VAL_FRACTION" \
      --split-seed "$SPLIT_SEED" \
      --samples-per-label "$SAMPLES_PER_LABEL" \
      --min-flow-packets "$MIN_FLOW_PACKETS" \
      --pcap-sampling-seed "$PCAP_SAMPLING_SEED" \
      --seqlen "$NETMAMBAPLUS_SEQLEN" \
      --packet-limit "$PACKET_LIMIT" \
      --idle-timeout "$IDLE_TIMEOUT" --active-timeout "$ACTIVE_TIMEOUT" \
      --pcap-backend "$PCAP_BACKEND" \
      --fingerprint "$FINGERPRINT" \
      --size-key "$SIZE_KEY" \
      --debias "$DEBIAS" \
      "${include_udp_args[@]}" "${dedup_args[@]}" "${recursive_args[@]}" \
      "${label_map_args[@]}" "${rebuild_args[@]}"

    for seed in $SEEDS; do
      out="$RESULT_ROOT/$dataset/netmambaplus/$plus_split_tag/seed$seed"
      run_logged "$out" env \
        "PYTHONPATH=$NETMAMBAPLUS_ROOT:$NETMAMBAPLUS_ROOT/src:$HYPERTOR_ROOT:${PYTHONPATH:-}" \
        "$NETMAMBAPLUS_PYTHON" "$NETMAMBAPLUS_ROOT/src/fine-tune.py" \
        --model fuse3_mamba_classifier \
        --dataset_type byte_size_interval \
        --num_packet 10 \
        --num_packet_byte 160 \
        --stride_size 4 \
        --seq_len "$NETMAMBAPLUS_SEQLEN" \
        --size_key "$SIZE_KEY" \
        --nb_classes "$nb_classes" \
        --finetune "$NETMAMBAPLUS_CHECKPOINT" \
        --data_path "$data_dir" \
        --output_dir "$out" \
        --ckpt_dir "$out" \
        --log_dir "$out" \
        --batch_size "$NETMAMBAPLUS_BATCH_SIZE" \
        --epochs "$NETMAMBAPLUS_EPOCHS" \
        --blr "$NETMAMBAPLUS_BLR" \
        --layer_decay 0.75 \
        --weight_decay 0.05 \
        --warmup_epochs 20 \
        --smoothing 0.1 \
        --num_workers 8 \
        --seed "$seed" \
        --device cuda \
        --no_amp
      run_logged "$out/eval" env \
        "PYTHONPATH=$NETMAMBAPLUS_ROOT:$NETMAMBAPLUS_ROOT/src:$HYPERTOR_ROOT:${PYTHONPATH:-}" \
        "$NETMAMBAPLUS_PYTHON" "$HERE/eval_netmambaplus_supervised.py" \
        --netmambaplus-root "$NETMAMBAPLUS_ROOT" \
        --data-dir "$data_dir" \
        --output-dir "$out" \
        --nb-classes "$nb_classes" \
        --batch-size "$NETMAMBAPLUS_BATCH_SIZE" \
        --size-key "$SIZE_KEY" \
        --seqlen "$NETMAMBAPLUS_SEQLEN" \
        --device cuda
    done
  fi
done

echo
echo "[DONE] supervised baseline runs completed."
