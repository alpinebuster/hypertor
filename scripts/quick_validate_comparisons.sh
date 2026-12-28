#!/usr/bin/env bash
#
# Run a small, isolated slice of the paper's main few-shot comparison.
# IMPORTANT: this script does NOT shorten any method's training/evaluation
# budget. Each method uses its existing launcher defaults and configured
# Python/checkpoint paths. The validation is "quick" only because its default
# scope is one dataset and one seed by default; SHOTS/MODELS can narrow it.
#
# Usage:
#   bash scripts/quick_validate_comparisons.sh
#   DATASETS="safesurf2025" SHOTS="5" SEEDS="2026" bash scripts/quick_validate_comparisons.sh
#   DATASETS="cicdarknet tcub safesurf2025 sc" SHOTS="5" \
#     AUGS="no_aug aug" MODELS="MAML ProtoNet MetaRockETC" \
#     bash scripts/quick_validate_comparisons.sh
#
# Override method environments/checkpoints in the same way as the individual
# run_*_all.sh launchers. The resolved HyperTor interpreter is passed to the
# methods sharing that environment. NetMamba/NetMamba+ Python and model-root
# variables are inherited; model-specific checkpoint overrides are forwarded
# only to their matching launcher when explicitly supplied.

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$HERE/.." && pwd)"

: "${HYPERTOR_ROOT:=$ROOT}"
: "${DATA_ROOT:=$HYPERTOR_ROOT/data}"
: "${CACHE_ROOT:=$DATA_ROOT}"
: "${RESULT_ROOT:=$ROOT/results/quick_validation}"
: "${DATASETS:=sc}"
: "${SHOTS:=5 10 20}"
: "${AUGS:=no_aug aug}"
: "${SEEDS:=2026}"
: "${MODELS:=MAML ProtoNet MetaRockETC LEXNet NetMamba NetMambaPlus}"
: "${FULL_AUG:=SimAll}"
: "${GPU:=0}"
: "${RUN_OURS:=1}"

# Match the shared few-shot split defaults while respecting caller overrides.
: "${Q_QUERY:=15}"
: "${ADAPTIVE_QUERY:=1}"
: "${TRAIN_FRACTION:=0.8}"
: "${SAMPLES_PER_LABEL:=0}"
: "${SPLIT_SEED:=2026}"
: "${INCLUDE_UDP:=0}"
: "${PCAP_BACKEND:=darkflow}"
: "${PCAP_DEDUPLICATE:=1}"
: "${IDLE_TIMEOUT:=120}"
: "${ACTIVE_TIMEOUT:=3600}"
: "${RECURSIVE:=1}"
: "${PCAP_SAMPLING_SEED:=2026}"
: "${MIN_FLOW_PACKETS:=5}"
: "${SEQLEN:=32}"
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
  echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
: "${PACKET_LIMIT:=$(( SEQLEN > 256 ? SEQLEN : 256 ))}"
: "${VAL_FRACTION:=0.1}"

[[ "$ADAPTIVE_QUERY" == 1 ]] || {
  echo "ADAPTIVE_QUERY=0 is not supported by the current HyperTor experiment protocol." >&2
  exit 2
}
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
  echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
if [[ ! "$PACKET_LIMIT" =~ ^[0-9]+$ || "$PACKET_LIMIT" -lt "$SEQLEN" || "$PACKET_LIMIT" -gt 1024 ]]; then
  echo "PACKET_LIMIT must be between SEQLEN and 1024" >&2; exit 2
fi
case "$INCLUDE_UDP" in 0|1) ;; *) echo "INCLUDE_UDP must be 0 or 1" >&2; exit 2 ;; esac
case "$PCAP_DEDUPLICATE" in 0|1) ;; *) echo "PCAP_DEDUPLICATE must be 0 or 1" >&2; exit 2 ;; esac
case "$RECURSIVE" in 0|1) ;; *) echo "RECURSIVE must be 0 or 1" >&2; exit 2 ;; esac

export HYPERTOR_ROOT DATA_ROOT CACHE_ROOT
export Q_QUERY ADAPTIVE_QUERY TRAIN_FRACTION SAMPLES_PER_LABEL SPLIT_SEED
export INCLUDE_UDP PCAP_BACKEND PCAP_DEDUPLICATE IDLE_TIMEOUT ACTIVE_TIMEOUT RECURSIVE
export PCAP_SAMPLING_SEED MIN_FLOW_PACKETS SEQLEN PACKET_LIMIT

read -r -a DATASET_LIST <<< "$DATASETS"
read -r -a SHOT_LIST <<< "$SHOTS"
read -r -a AUG_LIST <<< "$AUGS"
read -r -a SEED_LIST <<< "$SEEDS"
read -r -a MODEL_LIST <<< "$MODELS"

(( ${#DATASET_LIST[@]} > 0 )) || { echo "DATASETS must not be empty" >&2; exit 2; }
(( ${#SHOT_LIST[@]} > 0 )) || { echo "SHOTS must not be empty" >&2; exit 2; }
(( ${#AUG_LIST[@]} > 0 )) || { echo "AUGS must not be empty" >&2; exit 2; }
(( ${#SEED_LIST[@]} > 0 )) || { echo "SEEDS must not be empty" >&2; exit 2; }
(( ${#MODEL_LIST[@]} > 0 )) || { echo "MODELS must not be empty" >&2; exit 2; }

for dataset in "${DATASET_LIST[@]}"; do
  case "$dataset" in cicdarknet|tcub|safesurf2025|sc) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2 ;; esac
done
for shot in "${SHOT_LIST[@]}"; do
  case "$shot" in 5|10|20) ;; *) echo "Unsupported shot: $shot (choose 5, 10, 20)" >&2; exit 2 ;; esac
done
for aug in "${AUG_LIST[@]}"; do
  case "$aug" in no_aug|aug) ;; *) echo "Unknown AUGS entry: $aug" >&2; exit 2 ;; esac
done
for model in "${MODEL_LIST[@]}"; do
  case "$model" in
    MAML|ProtoNet|MetaRockETC|LEXNet|NetMamba|NetMambaPlus) ;;
    *) echo "Unknown comparison model: $model" >&2; exit 2 ;;
  esac
done
case "$FULL_AUG" in SimAll|SimLoss|SimNagle|SimShift) ;; *) echo "Unknown FULL_AUG: $FULL_AUG" >&2; exit 2 ;; esac
case "$RUN_OURS" in 0|1) ;; *) echo "RUN_OURS must be 0 or 1" >&2; exit 2 ;; esac

mkdir -p "$RESULT_ROOT"
PYTHON_BIN="${HYPERTOR_PYTHON:-python}"
if [[ -z "${HYPERTOR_PYTHON:-}" && -z "${PYTHON:-}" ]] && command -v poetry >/dev/null 2>&1; then
  poetry_python="$(cd -- "$ROOT" && poetry env info --executable 2>/dev/null || true)"
  if [[ -n "$poetry_python" ]]; then PYTHON_BIN="$poetry_python"; fi
elif [[ -n "${PYTHON:-}" && -z "${HYPERTOR_PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
fi
COMMON_ARGS=(
  --tables main
  --datasets "${DATASET_LIST[@]}"
  --comparison-shots "${SHOT_LIST[@]}"
  --main-augs "${AUG_LIST[@]}"
  --comparison-models "${MODEL_LIST[@]}"
  --seeds "${SEED_LIST[@]}"
  --full-aug "$FULL_AUG"
  --q "$Q_QUERY"
  --train-fraction "$TRAIN_FRACTION"
  --val-fraction "$VAL_FRACTION"
  --samples-per-label "$SAMPLES_PER_LABEL"
  --split-seed "$SPLIT_SEED"
  --sampling-seed "$PCAP_SAMPLING_SEED"
  --drop-seq-len "$MIN_FLOW_PACKETS"
  --seq-len "$SEQLEN"
  --packet-limit "$PACKET_LIMIT"
  --idle-timeout "$IDLE_TIMEOUT"
  --active-timeout "$ACTIVE_TIMEOUT"
  --pcap-backend "$PCAP_BACKEND"
  --data-root "$DATA_ROOT"
  --cache-root "$CACHE_ROOT"
  --result-root "$RESULT_ROOT"
  --python "$PYTHON_BIN"
)
if [[ "$INCLUDE_UDP" == 1 ]]; then COMMON_ARGS+=(--include-udp); else COMMON_ARGS+=(--no-include-udp); fi
if [[ "$PCAP_DEDUPLICATE" == 1 ]]; then COMMON_ARGS+=(--pcap-deduplicate); else COMMON_ARGS+=(--no-pcap-deduplicate); fi
if [[ "$RECURSIVE" == 1 ]]; then COMMON_ARGS+=(--recursive); else COMMON_ARGS+=(--no-recursive); fi

printf '\n[QUICK VALIDATION] dataset(s): %s\n' "$DATASETS"
printf '[QUICK VALIDATION] shot(s): %s | augmentation(s): %s | seed(s): %s\n' "$SHOTS" "$AUGS" "$SEEDS"
printf '[QUICK VALIDATION] models: %s | ours: %s | full augmentation: %s\n' "$MODELS" "$RUN_OURS" "$FULL_AUG"
printf '[QUICK VALIDATION] result root: %s | seqlen=%s packet_limit=%s\n' "$RESULT_ROOT" "$SEQLEN" "$PACKET_LIMIT"
printf '[BUDGET] Original per-method training/evaluation budgets are unchanged.\n'
printf '[ENV] HyperTor/shared Python: %s\n' "$PYTHON_BIN"
printf '[ENV] NetMamba Python: %s\n' "${NETMAMBA_PYTHON:-launcher default}"
printf '[ENV] NetMamba+ Python: %s\n' "${NETMAMBAPLUS_PYTHON:-launcher default}"
printf '[CHECKPOINT] NetMamba: %s\n' "${NETMAMBA_CHECKPOINT:-${CHECKPOINT:-launcher default}}"
printf '[CHECKPOINT] NetMamba+: %s\n\n' "${NETMAMBA_PLUS_CHECKPOINT:-${NETMAMBAPLUS_CHECKPOINT:-${CHECKPOINT:-launcher default}}}"

if [[ "$RUN_OURS" == 1 ]]; then
  echo "[RUN] Ours / HyperTor (native full training budget)"
  "$PYTHON_BIN" "$ROOT/scripts/run_experiments.py" \
    "${COMMON_ARGS[@]}" \
    --gpu "$GPU"
fi

for model in "${MODEL_LIST[@]}"; do
  case "$model" in
    MAML) launcher="$ROOT/data/exps/MAML/run_maml_all.sh" ;;
    ProtoNet) launcher="$ROOT/data/exps/ProtoNet/run_protonet_all.sh" ;;
    MetaRockETC) launcher="$ROOT/data/exps/MetaRockETC/run_metarocketc_all.sh" ;;
    LEXNet) launcher="$ROOT/data/exps/LEXNet/run_lexnet_all.sh" ;;
    NetMamba) launcher="$ROOT/data/exps/NetMamba/run_netmamba_byte_all.sh" ;;
    NetMambaPlus) launcher="$ROOT/data/exps/NetMambaPlus/run_netmambaplus_all.sh" ;;
  esac

  model_augs="${AUGS}"
  if [[ "$model" == NetMamba ]]; then
    if [[ " ${AUG_LIST[*]} " != *" no_aug "* ]]; then
      echo "[SKIP] NetMamba has no sequence-Aug setting (paper table: N/A)."
      continue
    fi
    model_augs="no_aug"
    if [[ " ${AUG_LIST[*]} " == *" aug "* ]]; then
      echo "[INFO] NetMamba Aug is N/A; only no_aug will be run."
    fi
  fi

  echo "[RUN] $model | DATASETS=$DATASETS | SHOTS=$SHOTS | AUGS=$model_augs | SEEDS=$SEEDS"
  baseline_env=(
    DATASETS="$DATASETS" \
    SHOTS="$SHOTS" \
    AUGS="$model_augs" \
    SEEDS="$SEEDS" \
    RESULT_ROOT="$RESULT_ROOT/comparisons/$model"
  )
  if [[ "$model" == MAML || "$model" == ProtoNet || "$model" == MetaRockETC || "$model" == LEXNet ]]; then
    baseline_env+=(PYTHON="$PYTHON_BIN")
  elif [[ "$model" == NetMamba && -n "${NETMAMBA_CHECKPOINT:-}" ]]; then
    baseline_env+=(CHECKPOINT="$NETMAMBA_CHECKPOINT")
  elif [[ "$model" == NetMambaPlus ]]; then
    if [[ -n "${NETMAMBA_PLUS_CHECKPOINT:-}" ]]; then
      baseline_env+=(CHECKPOINT="$NETMAMBA_PLUS_CHECKPOINT")
    elif [[ -n "${NETMAMBAPLUS_CHECKPOINT:-}" ]]; then
      baseline_env+=(CHECKPOINT="$NETMAMBAPLUS_CHECKPOINT")
    fi
  fi
  env "${baseline_env[@]}" bash "$launcher"
done

# Re-read all results after the native and baseline jobs have completed.
echo "[COLLECT] refreshing the main comparison CSV/TeX tables"
"$PYTHON_BIN" "$ROOT/scripts/run_experiments.py" \
  "${COMMON_ARGS[@]}" \
  --collect-only

printf '\n[DONE] Quick validation completed. Results are isolated under:\n%s\n' "$RESULT_ROOT"
