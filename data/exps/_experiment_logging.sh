#!/usr/bin/env bash
# Shared logging helpers for the baseline comparison launchers.
# Source this file from a run_*_all.sh script after its environment is set.

_EXPERIMENT_LOG_ENV_VARS=(
  PATH LD_LIBRARY_PATH CUDA_HOME CONDA_PREFIX VIRTUAL_ENV PYENV_ROOT PYTHONPATH PYTHONUNBUFFERED
  CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMBA_NUM_THREADS
  CUBLAS_WORKSPACE_CONFIG DATA_ROOT CACHE_ROOT RESULT_ROOT LOG_ROOT DATASETS SHOTS AUGS SEEDS PYTHON
  HYPERTOR_ROOT LEXNET_ROOT LEXNET_ADAPTER_ROOT METAROCKETC_ROOT
  NETMAMBA_ROOT NETMAMBA_ADAPTER_ROOT NETMAMBAPLUS_ROOT NETMAMBAPLUS_ADAPTER_ROOT EASYFSL_ROOT
  CHECKPOINT NETMAMBA_CHECKPOINT NETMAMBAPLUS_CHECKPOINT
  HYPERTOR_PYTHON LEXNET_PYTHON NETMAMBA_PYTHON NETMAMBAPLUS_PYTHON NUMBA_THREADS
  METHODS TRAIN_FRACTION VAL_FRACTION SPLIT_SEED DATA_SEED INCLUDE_UDP PCAP_BACKEND PCAP_DEDUPLICATE
  LEXNET_DEVICE LEXNET_TRAIN_STEPS LEXNET_BATCH_SIZE LEXNET_VAL_EVERY LEXNET_VAL_PASSES LEXNET_VAL_PATIENCE LEXNET_VAL_MIN_PATIENCE_STEPS
  BATCH_LOG_EVERY LEXNET_BATCH_LOG_EVERY
  RUN_ID EXPERIMENT_RESULT_ROOT_EXACT
  NETMAMBA_EPOCHS NETMAMBA_BATCH_SIZE NETMAMBA_BLR
  NETMAMBAPLUS_EPOCHS NETMAMBAPLUS_BATCH_SIZE NETMAMBAPLUS_BLR
  Q_QUERY ADAPTIVE_QUERY DATA_PCAP_DIR CLASS_LABELS LABEL_MAP
  IDLE_TIMEOUT ACTIVE_TIMEOUT LABEL_MAP_ROOT FLOW_MODE SIZE_KEY DEBIAS AUG_VARIANTS AUG_SEED
  SAMPLES_PER_LABEL MIN_FLOW_PACKETS PCAP_SAMPLING_SEED PACKET_LIMIT RECURSIVE
  FINGERPRINT REBUILD_CACHE
  TASK_NUM TRAIN_STEPS WEIGHT_DECAY EPOCHS EPISODES_PER_EPOCH LEARNING_RATE MOMENTUM
  SCHEDULER_MILESTONES SCHEDULER_GAMMA NUM_FEATURES CHANNELS INNER_STEPS INNER_LR META_LR
  VAL_EVERY VAL_PATIENCE VAL_EPISODES EVAL_EPISODES BATCH_SIZE FT_STEPS FT_BATCH_SIZE
  FT_LR LAYER_DECAY
)

_experiment_log_write_exports() {
  local name
  for name in "${_EXPERIMENT_LOG_ENV_VARS[@]}"; do
    if [[ -v "$name" ]]; then
      printf 'export %s=%q\n' "$name" "${!name}"
    fi
  done
}

_experiment_log_write_command_file() {
  local file="$1"
  shift
  {
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'cd -- %q\n' "$PWD"
    _experiment_log_write_exports
    printf 'exec'
    printf ' %q' "$@"
    printf '\n'
  } > "$file"
  chmod +x "$file"
}

_experiment_log_finish() {
  local status=$?
  trap - EXIT
  printf '\n[%s] FINISH exit_code=%d\n' "$(date -Is)" "$status"
  exit "$status"
}

# Standalone comparison launchers get an isolated result namespace. The
# central experiment runner already passes a path under runs/<run-id>, so do
# not create a second nested run directory in that case.
ensure_timestamped_result_root() {
  local root="${RESULT_ROOT:-./results}"
  if [[ "${EXPERIMENT_RESULT_ROOT_EXACT:-0}" == "1" || "$root" == "${_EXPERIMENT_RESERVED_ROOT:-}" ]]; then
    RESULT_ROOT="$root"
    export RESULT_ROOT
    return 0
  fi
  local run_id="${RUN_ID:-$(date +%Y%m%d_%H%M%S_%N)_$$}"
  if [[ "$run_id" == */* || "$run_id" == . || "$run_id" == .. ]]; then
    echo "Invalid RUN_ID: $run_id" >&2; return 2
  fi
  RESULT_ROOT="${root%/}/runs/$run_id"
  mkdir -p -- "$(dirname -- "$RESULT_ROOT")" || return
  mkdir -- "$RESULT_ROOT" || { echo "Run already exists: $RESULT_ROOT" >&2; return 1; }
  _EXPERIMENT_RESERVED_ROOT="$RESULT_ROOT"
  export RESULT_ROOT
}

init_experiment_logging() {
    local launcher="${1:-$0}"
    shift || true
    local command_dir="${BATCH_COMMAND_DIR:-./results/_logs}"
    local stamp
    stamp="$(date +%Y%m%d_%H%M%S_%N)_$$"
    mkdir -p "$command_dir"

    BATCH_COMMAND="${command_dir}/$(basename "${launcher%.*}")_${stamp}.commands.sh"
    BATCH_LOG=""
    if [[ "${KEEP_BATCH_LOG:-0}" == "1" ]]; then
        BATCH_LOG="${command_dir}/$(basename "${launcher%.*}")_${stamp}.log"
        exec > >(tee -a "$BATCH_LOG") 2>&1
    fi

    export BATCH_LOG BATCH_COMMAND
    # Python owns per-experiment logs. By default, do not create a duplicate
    # shell/batch log; KEEP_BATCH_LOG=1 is an explicit opt-in for orchestration.
    export EXPERIMENT_BATCH_LOG_FROM_NOHUP=1
    export EXPERIMENT_BATCH_LOG="$BATCH_LOG"
    export EXPERIMENT_BATCH_COMMAND="$BATCH_COMMAND"

    _experiment_log_write_command_file "$BATCH_COMMAND" bash "$launcher" "$@"

    printf '[BATCH START] launcher=%s
' "$launcher"
    printf '[BATCH LOG] %s
' "${BATCH_LOG:-disabled (Python experiment logs only)}"
    printf '[BATCH COMMAND] %s
' "$BATCH_COMMAND"
    printf '[BATCH ARGS] %s
' "$*"
}

# Reserve the leaf before writing any commands, even in a shared batch root.
reserve_experiment_output() {
    local output_dir="$1"
    if [[ "$output_dir" == "${_EXPERIMENT_RESERVED_OUTPUT:-}" ]]; then return 0; fi
    mkdir -p -- "$(dirname -- "$output_dir")" || return
    mkdir -- "$output_dir" || { echo "Run already exists: $output_dir" >&2; return 1; }
    _EXPERIMENT_RESERVED_OUTPUT="$output_dir"
}

record_experiment_command() {
    if (($# < 3)); then
        echo "record_experiment_command requires an output directory, a label and a command" >&2
        return 2
    fi
    local output_dir="$1"
    local label="$2"
    shift 2
    reserve_experiment_output "$output_dir" || return
    local command_file="$output_dir/commands.sh"
    if [[ ! -f "$command_file" ]]; then
        {
            printf '#!/usr/bin/env bash\n'
            printf 'set -euo pipefail\n'
            printf 'cd -- %q\n' "$PWD"
            _experiment_log_write_exports
        } > "$command_file"
    fi
    {
        printf '\n# %s\n' "$label"
        printf '%q' "$1"
        shift
        printf ' %q' "$@"
        printf '\n'
    } >> "$command_file"
    chmod +x "$command_file"
}

run_logged() {
    # One replayable command file is retained beside every experiment result.
    local output_dir="$1"
    shift
    record_experiment_command "$output_dir" "experiment command" "$@" || return
    printf '[RUN] %s\n' "$*"
    "$@"
    local status=$?
    _EXPERIMENT_RESERVED_OUTPUT=""
    return "$status"
}

# Like run_logged, but returns stdout to the caller (used by the NetMamba+
# preparation step, whose stdout is the resolved cache filename).
run_logged_capture() {
  if (($# < 2)); then
    echo "run_logged_capture requires an output directory and a command" >&2
    return 2
  fi
  local output_dir="$1"
  shift
  mkdir -p "$output_dir"
  local stdout_file
  stdout_file="$(mktemp "${TMPDIR:-/tmp}/experiment-stdout.XXXXXX")"
  {
    printf '\n[%s] START (stdout captured)\\nPWD: %q\\nCOMMAND:' "$(date -Is)" "$PWD"
    printf ' %q' "$@"
    printf '\n'
  } >&2
  local status
  set +e
  "$@" > "$stdout_file" 2>&1
  status=$?
  set -e
  if [[ -n "${EXPERIMENT_BATCH_LOG:-}" && -s "$stdout_file" ]]; then
    cat "$stdout_file" >> "$EXPERIMENT_BATCH_LOG"
  fi
  printf '[%s] FINISH exit_code=%d\\n' "$(date -Is)" "$status" >&2
  if ((status == 0)); then
    cat "$stdout_file"
  fi
  rm -f "$stdout_file"
  return "$status"
}
