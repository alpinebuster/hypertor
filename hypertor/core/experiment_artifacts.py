from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shlex
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from hypertor.core.experiment_logging import configure_experiment_logging
from hypertor.core.run_directories import claim_run_directory


SCHEMA_VERSION = 1

# Capture reproducibility-relevant variables, never arbitrary environment
# variables (which may contain credentials or unrelated secrets).
ENVIRONMENT_KEYS = (
    "PATH",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "CUDA_VISIBLE_DEVICES",
    "CONDA_PREFIX",
    "VIRTUAL_ENV",
    "PYENV_ROOT",
    "PYTHONPATH",
    "PYTHONUNBUFFERED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "CUBLAS_WORKSPACE_CONFIG",
    "DATA_ROOT",
    "CACHE_ROOT",
    "RESULT_ROOT",
    "LOG_ROOT",
    "DATASETS",
    "DATA_PCAP_DIR",
    "CLASS_LABELS",
    "LABEL_MAP",
    "LABEL_MAP_ROOT",
    "SHOTS",
    "AUGS",
    "SEEDS",
    "RUN_ID",
    "HYPERTOR_ROOT",
    "HYPERTOR_PYTHON",
    "LEXNET_ROOT",
    "LEXNET_PYTHON",
    "METAROCKETC_ROOT",
    "NETMAMBA_ROOT",
    "NETMAMBA_PYTHON",
    "NETMAMBAPLUS_ROOT",
    "NETMAMBAPLUS_PYTHON",
    "CHECKPOINT",
    "NETMAMBA_CHECKPOINT",
    "NETMAMBAPLUS_CHECKPOINT",
    "DATA_SEED",
    "SPLIT_SEED",
    "PCAP_SAMPLING_SEED",
    "SAMPLES_PER_LABEL",
    "RECURSIVE",
    "PCAP_RECURSIVE",
    "PCAP_FINGERPRINT",
    "PCAP_PACKET_LIMIT",
    "PCAP_IDLE_TIMEOUT",
    "PCAP_ACTIVE_TIMEOUT",
    "K_SHOT",
    "ADAPTIVE_QUERY",
    "AUG",
    "SEED",
    "OUTPUT_DIR",
    "DEVICE",
    "NUM_WORKERS",
    "SOURCE_EPOCHS",
    "SOURCE_BATCH_SIZE",
    "PREPARE_ONLY",
    "TRAIN_FRACTION",
    "VAL_FRACTION",
    "INCLUDE_UDP",
    "PCAP_BACKEND",
    "PCAP_DEDUPLICATE",
    "IDLE_TIMEOUT",
    "ACTIVE_TIMEOUT",
    "MIN_FLOW_PACKETS",
    "PACKET_LIMIT",
    "SEQLEN",
    "FLOW_MODE",
    "SIZE_KEY",
    "DEBIAS",
    "AUG_VARIANTS",
    "AUG_SEED",
    "FINGERPRINT",
    "REBUILD_CACHE",
    "TASK_NUM",
    "TRAIN_STEPS",
    "WEIGHT_DECAY",
    "EPOCHS",
    "EPISODES_PER_EPOCH",
    "LEARNING_RATE",
    "MOMENTUM",
    "SCHEDULER_MILESTONES",
    "SCHEDULER_GAMMA",
    "NUM_FEATURES",
    "CHANNELS",
    "INNER_STEPS",
    "INNER_LR",
    "META_LR",
    "VAL_EVERY",
    "VAL_PATIENCE",
    "VAL_EPISODES",
    "EVAL_EPISODES",
    "Q_QUERY",
    "BATCH_SIZE",
    "FT_STEPS",
    "FT_BATCH_SIZE",
    "FT_LR",
    "LAYER_DECAY",
)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value.expanduser())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist())
        except (TypeError, ValueError):
            pass
    return str(value)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            _jsonable(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _current_command() -> list[str]:
    argv = list(sys.argv)
    if argv:
        script = Path(argv[0]).expanduser()
        if script.is_file():
            argv[0] = str(script.resolve())
    return [sys.executable, *argv]


def _environment() -> dict[str, str]:
    return {key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ}


def write_commands_file(
    output_dir: str | Path,
    command: list[str] | None = None,
    *,
    cwd: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Write the direct replay command if a launcher has not already done so."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    invocation = list(command or _current_command())
    working_directory = Path(cwd or Path.cwd()).expanduser().resolve()
    env = dict(_environment() if environment is None else environment)
    path = out / "commands.sh"
    if path.exists():
        path.chmod(path.stat().st_mode | 0o111)
        return path
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd -- {shlex.quote(str(working_directory))}",
    ]
    lines.extend(
        f"export {name}={shlex.quote(str(value))}"
        for name, value in env.items()
    )
    lines.extend(["", "# Re-run this experiment", f"exec {shlex.join(invocation)}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)
    return path


def start_experiment(
    output_dir: str | Path,
    *,
    method: str,
    dataset: str,
    config: Mapping[str, Any],
    model_input: Mapping[str, Any],
    command: list[str] | None = None,
    environment: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """Create the standard command, manifest, metadata and Python log files."""
    out = claim_run_directory(output_dir, marker=".experiment-started",
                              allowed=("commands.sh", ".supervised-started"))
    working_directory = Path(cwd or Path.cwd()).expanduser().resolve()
    invocation = list(command or _current_command())
    env = dict(_environment() if environment is None else environment)
    write_commands_file(out, invocation, cwd=working_directory, environment=env)

    normalized_config = _jsonable(config)
    normalized_input = _jsonable(model_input)
    run_metadata = {
        "schema": "hypertor.run-metadata",
        "schema_version": SCHEMA_VERSION,
        "status": "started",
        "run_directory": str(out),
        "started_at": _now(),
        "method": method,
        "dataset": dataset,
        "cwd": str(working_directory),
        "host": socket.gethostname(),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "command": invocation,
        "commands_file": "commands.sh",
        "manifest_file": "manifest.json",
        "data_metadata_file": "data_metadata.json",
        "environment": env,
        "config": normalized_config,
    }
    manifest = {
        "schema": "hypertor.experiment-manifest",
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "dataset": dataset,
        "config": normalized_config,
        "model_input": normalized_input,
    }
    data_metadata = {
        "schema": "hypertor.data-metadata",
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "dataset": dataset,
        "model_input": normalized_input,
        "data_status": "pending",
        "data": {},
    }
    _write_json(out / "run_metadata.json", run_metadata)
    _write_json(out / "manifest.json", manifest)
    _write_json(out / "data_metadata.json", data_metadata)
    configure_experiment_logging(
        out / "experiment.log", method=method, dataset=dataset, config=normalized_config
    )
    return out


def update_experiment_data(
    output_dir: str | Path, data: Mapping[str, Any]
) -> None:
    """Persist the actual source/cache/split details once data is available."""
    out = Path(output_dir).expanduser().resolve()
    manifest_path = out / "manifest.json"
    data_path = out / "data_metadata.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = json.loads(data_path.read_text(encoding="utf-8"))
    normalized_data = _jsonable(data)
    merged_data = dict(metadata.get("data", {}))
    merged_data.update(normalized_data)
    manifest["data"] = merged_data
    metadata["data"] = merged_data
    metadata["data_status"] = "available"
    metadata["updated_at"] = _now()
    _write_json(manifest_path, manifest)
    _write_json(data_path, metadata)


def update_run_metadata(output_dir: str | Path, **updates: Any) -> None:
    out = Path(output_dir).expanduser().resolve()
    path = out / "run_metadata.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(_jsonable(updates))
    _write_json(path, payload)


def finish_experiment(
    output_dir: str | Path,
    *,
    result_file: str | None = "results.json",
    status: str = "completed",
) -> None:
    """Mark a run complete and bind its result checksum into run metadata."""
    out = Path(output_dir).expanduser().resolve()
    result_path = out / result_file if result_file else None
    updates: dict[str, Any] = {
        "status": status,
        "finished_at": _now(),
        "result_file": result_file,
    }
    if result_path is not None and result_path.is_file():
        updates["result_sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    update_run_metadata(out, **updates)
