#!/usr/bin/env bash
# Shared logging helpers for the baseline comparison launchers.
# Source this file from a run_*_all.sh script after its environment is set.

_EXPERIMENT_LOG_ENV_VARS=(
  PATH LD_LIBRARY_PATH CUDA_HOME CONDA_PREFIX VIRTUAL_ENV OMP_NUM_THREADS MKL_NUM_THREADS
  DATA_ROOT CACHE_ROOT RESULT_ROOT LOG_ROOT DATASETS SHOTS AUGS SEEDS PYTHON
  HYPERTOR_ROOT LEXNET_ROOT LEXNET_ADAPTER_ROOT METAROCKETC_ROOT
  NETMAMBA_ROOT NETMAMBA_ADAPTER_ROOT NETMAMBAPLUS_ROOT NETMAMBAPLUS_ADAPTER_ROOT EASYFSL_ROOT
  CHECKPOINT NETMAMBA_CHECKPOINT NETMAMBAPLUS_CHECKPOINT
  HYPERTOR_PYTHON LEXNET_PYTHON NETMAMBA_PYTHON NETMAMBAPLUS_PYTHON CUDA_VISIBLE_DEVICES NUMBA_THREADS
  METHODS TRAIN_FRACTION VAL_FRACTION SPLIT_SEED INCLUDE_UDP PCAP_BACKEND PCAP_DEDUPLICATE
  LEXNET_DEVICE LEXNET_TRAIN_STEPS LEXNET_BATCH_SIZE LEXNET_VAL_EVERY LEXNET_VAL_PASSES LEXNET_VAL_PATIENCE LEXNET_VAL_MIN_PATIENCE_STEPS
  NETMAMBA_EPOCHS NETMAMBA_BATCH_SIZE NETMAMBA_BLR
  NETMAMBAPLUS_EPOCHS NETMAMBAPLUS_BATCH_SIZE NETMAMBAPLUS_BLR
  Q_QUERY ADAPTIVE_QUERY DATA_PCAP_DIR CLASS_LABELS LABEL_MAP
  IDLE_TIMEOUT ACTIVE_TIMEOUT LABEL_MAP_ROOT FLOW_MODE SIZE_KEY DEBIAS AUG_VARIANTS AUG_SEED
  SAMPLES_PER_LABEL MIN_FLOW_PACKETS PCAP_SAMPLING_SEED PACKET_LIMIT RECURSIVE
  FINGERPRINT REBUILD_CACHE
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

init_experiment_logging() {
  if (($# < 1)); then
    echo "init_experiment_logging requires the launcher path" >&2
    return 2
  fi

  local launcher="$1"
  shift
  local launcher_path="$launcher"
  if [[ "$launcher_path" != /* ]]; then
    launcher_path="$PWD/$launcher_path"
  fi

  local log_root="${LOG_ROOT:-${RESULT_ROOT:-./results}/_logs}"
  mkdir -p "$log_root"
  local stem="${launcher##*/}"
  stem="${stem%.sh}"
  local timestamp suffix=0 suffix_text=""
  timestamp="$(date +%Y%m%d_%H%M%S)"
  while [[ -e "$log_root/${stem}_${timestamp}${suffix_text}.log" ]]; do
    suffix=$((suffix + 1))
    suffix_text="_$suffix"
  done

  EXPERIMENT_BATCH_LOG="$log_root/${stem}_${timestamp}${suffix_text}.log"
  EXPERIMENT_BATCH_COMMAND="$log_root/${stem}_${timestamp}${suffix_text}.command.sh"
  export EXPERIMENT_BATCH_LOG EXPERIMENT_BATCH_COMMAND

  {
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'cd -- %q\n' "$PWD"
    _experiment_log_write_exports
    printf 'exec bash %q' "$launcher_path"
    if (($#)); then printf ' %q' "$@"; fi
    printf '\n'
  } > "$EXPERIMENT_BATCH_COMMAND"
  chmod +x "$EXPERIMENT_BATCH_COMMAND"

  # Tee the complete launcher output (including errors) into a timestamped log.
  exec > >(tee -a "$EXPERIMENT_BATCH_LOG") 2>&1
  printf '[%s] START launcher=%s\n' "$(date -Is)" "$launcher_path"
  printf '[%s] PWD=%s\n' "$(date -Is)" "$PWD"
  printf '[%s] BATCH_LOG=%s\n' "$(date -Is)" "$EXPERIMENT_BATCH_LOG"
  printf '[%s] BATCH_COMMAND=%s\n' "$(date -Is)" "$EXPERIMENT_BATCH_COMMAND"
  printf '[%s] ARGS=' "$(date -Is)"
  if (($#)); then printf '%q ' "$@"; fi
  printf '\n'
  trap _experiment_log_finish EXIT
}

run_logged() {
  if (($# < 2)); then
    echo "run_logged requires an output directory and a command" >&2
    return 2
  fi
  local output_dir="$1"
  shift
  mkdir -p "$output_dir"
  local log_file="$output_dir/run.log"
  _experiment_log_write_command_file "$output_dir/command.sh" "$@"

  {
    printf '\n[%s] START\n' "$(date -Is)"
    printf 'PWD: %q\nCOMMAND:' "$PWD"
    printf ' %q' "$@"
    printf '\n'
  } | tee -a "$log_file"

  local status
  set +e
  "$@" 2>&1 | tee -a "$log_file"
  status=${PIPESTATUS[0]}
  set -e
  printf '[%s] FINISH exit_code=%d\n' "$(date -Is)" "$status" | tee -a "$log_file"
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
  local log_file="$output_dir/run.log"
  local stdout_file
  stdout_file="$(mktemp "$output_dir/.stdout.XXXXXX")"
  _experiment_log_write_command_file "$output_dir/command.sh" "$@"

  {
    printf '\n[%s] START (stdout captured)\n' "$(date -Is)"
    printf 'PWD: %q\nCOMMAND:' "$PWD"
    printf ' %q' "$@"
    printf '\n'
  } | tee -a "$log_file" >&2

  local status
  set +e
  "$@" > "$stdout_file" 2> >(tee -a "$log_file" >&2)
  status=$?
  set -e
  if [[ -s "$stdout_file" ]]; then
    cat "$stdout_file" >> "$log_file"
  fi
  printf '[%s] FINISH exit_code=%d\n' "$(date -Is)" "$status" | tee -a "$log_file" >&2
  if ((status == 0)); then
    cat "$stdout_file"
  fi
  rm -f "$stdout_file"
  return "$status"
}
