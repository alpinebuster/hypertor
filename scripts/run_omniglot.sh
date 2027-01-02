#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-smoke}"
PYTHON="${HYPERTOR_PYTHON:-python}"
DATA_DIR="${OMNIGLOT_DATA_DIR:-$ROOT/data/omniglot}"

RESULT_ROOT="${OMNIGLOT_RESULT_ROOT:-$ROOT/results/omniglot/runs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${OMNIGLOT_RUN_DIR:-$RESULT_ROOT/${MODE}_${STAMP}}"

case "$MODE" in
  smoke)
    TRAIN_STEPS="${OMNIGLOT_TRAIN_STEPS:-2}"
    SAVE_EVERY="${OMNIGLOT_SAVE_EVERY:-1}"
    EVAL_TASKS="${OMNIGLOT_EVAL_TASKS:-5}"
    EVAL_BATCHES="${OMNIGLOT_EVAL_BATCHES:-1}"
    EVAL_BATCH_SIZE="${OMNIGLOT_EVAL_BATCH_SIZE:-40}"
    ;;
  full)
    TRAIN_STEPS="${OMNIGLOT_TRAIN_STEPS:-4000000}"
    SAVE_EVERY="${OMNIGLOT_SAVE_EVERY:-50000}"
    EVAL_TASKS="${OMNIGLOT_EVAL_TASKS:-1024}"
    EVAL_BATCHES="${OMNIGLOT_EVAL_BATCHES:-16}"
    EVAL_BATCH_SIZE="${OMNIGLOT_EVAL_BATCH_SIZE:-100}"
    ;;
  *)
    echo "Usage: $0 [smoke|full]" >&2
    exit 2
    ;;
esac

# Fail before creating a run or downloading data if the selected environment
# is missing a runtime dependency required by the training logger/dataset.
"$PYTHON" -c 'import torch, torchvision, tensorboard; print(f"[OMNIGLOT] torch={torch.__version__} torchvision={torchvision.__version__} tensorboard={tensorboard.__version__}")'

mkdir -p "$DATA_DIR" "$(dirname "$RUN_DIR")"
if [[ -e "$RUN_DIR" && -n "$(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "Refusing to overwrite non-empty run directory: $RUN_DIR" >&2
  exit 2
fi
mkdir -p "$RUN_DIR"

COMMON_ARGS=(
  "--train_dataset=omniglot:0-1149"
  "--test_dataset=omniglot:1200-1622"
  "--eval_datasets=omniglot"
  "--data_numpy_dir=$DATA_DIR"
  "--image_size=28"
  "--num_labels=20"
  "--samples_transformer=20"
  "--samples_cnn=60"
  "--balanced_batches=true"
  "--per_label_augmentation=true"
  "--random_rotate_by_90=true"
  "--test_random_rotate_by_90=false"
  "--shuffle_labels_seed=2022"
  "--smooth_probability=0.0"
  "--negate_probability=0.0"
  "--test_smooth_probability=0.0"
  "--test_negate_probability=0.0"
  "--cnn_model_name=maxpool-4-layer"
  "--num_layerwise_features=8"
  "--default_num_channels=8"
  "--optimizer=sgd"
  "--learning_rate=0.02"
  "--learning_momentum=0.0"
  "--learning_rate_decay_steps=100000"
  "--learning_rate_decay_rate=0.95"
  "--lw_key_query_dim=1.0"
  "--lw_value_dim=1.0"
  "--lw_inner_dim=1.0"
  "--lw_weight_allocation=output"
  "--lw_use_nonlinear_feature=false"
  "--lw_generate_bias=false"
  "--lw_generate_bn=false"
  "--use_decoder=false"
  "--add_trainable_weights=false"
  "--embedding_dim=32"
  "--num_layers=3"
  "--heads=2"
  "--kernel_size=3"
  "--stride=1"
  "--shared_feature_extractor=4-layer"
  "--shared_input_dim=1"
  "--shared_features_dim=32"
  "--shared_feature_extractor_padding=same"
  "--layerwise_generator=joint"
  "--dropout_rate=0.0"
  "--use_darkflow=false"
  "--use_variable_proto=false"
  "--pcap_train_fraction=0.0"
  "--pcap_adaptive_query=false"
  "--gpus=visible"
  "--experiment_seed=2022"
  "--eval_seed=2022"
  "--train_log_dir=$RUN_DIR"
)

if [[ "$MODE" == "full" ]]; then
  COMMON_ARGS+=("--require_cuda=true")
fi

TRAIN_CMD=("$PYTHON" -m hypertor.train "${COMMON_ARGS[@]}" \
  "--train_steps=$TRAIN_STEPS" "--steps_between_saves=$SAVE_EVERY")
EVAL_CMD=("$PYTHON" -m hypertor.evaluate "${COMMON_ARGS[@]}" \
  "--train_steps=$TRAIN_STEPS" "--eval_batch_size=$EVAL_BATCH_SIZE" \
  "--num_task_evals=$EVAL_TASKS" "--num_eval_batches=$EVAL_BATCHES" \
  "--eval_once=true")

# The command file is the canonical replay record for both phases.
{
  echo '#!/usr/bin/env bash'
  echo 'set -euo pipefail'
  printf 'cd -- %q\n\n' "$ROOT"
  echo '# Training command'
  printf '%q ' "${TRAIN_CMD[@]}"
  printf '\n\n# Evaluation command\n'
  printf '%q ' "${EVAL_CMD[@]}"
  printf '\n'
} > "$RUN_DIR/commands.sh"
chmod 755 "$RUN_DIR/commands.sh"

# Record stable run and dataset metadata before the first subprocess starts.
"$PYTHON" - "$RUN_DIR" "$DATA_DIR" "$MODE" "$TRAIN_STEPS" "$EVAL_TASKS" "$EVAL_BATCHES" "$EVAL_BATCH_SIZE" <<'PY'
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

run_dir, data_dir, mode, train_steps, eval_tasks, eval_batches, eval_batch_size = sys.argv[1:]
run_dir = Path(run_dir)
config = {
    "mode": mode,
    "train_steps": int(train_steps),
    "eval_tasks": int(eval_tasks),
    "eval_batches": int(eval_batches),
    "eval_batch_size": int(eval_batch_size),
    "optimizer": "SGD",
    "learning_rate": 0.02,
    "learning_rate_decay": {"steps": 100000, "rate": 0.95},
    "experiment_seed": 2022,
    "eval_seed": 2022,
    "shuffle_labels_seed": 2022,
    "random_rotate_by_90": True,
    "test_random_rotate_by_90": False,
    "n_way": 20,
    "support_per_class": 1,
    "query_per_class_train": 3,
    "image_size": 28,
    "normalization": "pixel / 128.0 - 1.0",
}
metadata = {
    "schema": "hypertor.run-metadata",
    "schema_version": 1,
    "status": "started",
    "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "method": "HyperTransformer-PyTorch reference validation",
    "dataset": "omniglot",
    "python": sys.executable,
    "python_version": platform.python_version(),
    "commands_file": "commands.sh",
    "manifest_file": "manifest.json",
    "data_metadata_file": "data_metadata.json",
    "config": config,
}
manifest = {
    "schema": "hypertor.experiment-manifest",
    "schema_version": 1,
    "method": metadata["method"],
    "dataset": "omniglot",
    "config": config,
    "model_input": {
        "type": "grayscale character image",
        "channels": 1,
        "shape": [1, 28, 28],
        "normalization": config["normalization"],
    },
    "split": {
        "train_classes": [0, 1149],
        "validation_classes": [1150, 1199],
        "test_classes": [1200, 1622],
    },
}
data_metadata = {
    "schema": "hypertor.data-metadata",
    "schema_version": 1,
    "dataset": "omniglot",
    "data_status": "pending",
    "cache_root": str(Path(data_dir).resolve()),
    "expected_classes": 1623,
    "expected_samples_per_class": 20,
    "expected_source_image_size": 105,
    "resized_image_size": 28,
    "class_order": "provided upstream cache when present; otherwise torchvision background then evaluation, sorted character order per split",
    "split": manifest["split"],
    "model_input": manifest["model_input"],
}
for name, payload in (("run_metadata.json", metadata), ("manifest.json", manifest), ("data_metadata.json", data_metadata)):
    (run_dir / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

LOG_FILE="$RUN_DIR/experiment.log"
set +e
{
  echo "[OMNIGLOT] mode=$MODE run_dir=$RUN_DIR"
  echo "[OMNIGLOT] cache_dir=$DATA_DIR"
  echo "[OMNIGLOT] Python=$PYTHON"
  echo "[OMNIGLOT] Starting meta-training"
  "${TRAIN_CMD[@]}" || exit $?
  echo "[OMNIGLOT] Starting episodic evaluation"
  "${EVAL_CMD[@]}" || exit $?
} 2>&1 | tee "$LOG_FILE"
STATUS=${PIPESTATUS[0]}
set -e

"$PYTHON" - "$RUN_DIR" "$STATUS" "$DATA_DIR" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

run_dir, status, data_dir = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
run_meta_path = run_dir / "run_metadata.json"
data_meta_path = run_dir / "data_metadata.json"
run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
data_meta = json.loads(data_meta_path.read_text(encoding="utf-8"))
cache_meta = data_dir / "omniglot_metadata.json"
if cache_meta.is_file():
    data_meta["data_status"] = "available"
    source_meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    data_meta["source_metadata"] = source_meta
    data_meta["class_order"] = source_meta.get("class_order", data_meta["class_order"])
    data_meta["classes"] = source_meta.get("classes")
    data_meta["samples_per_class"] = source_meta.get("samples_per_class")
    data_meta["source_image_shape"] = source_meta.get("image_shape") or source_meta.get("image_shapes")
else:
    data_meta["data_status"] = "available" if (data_dir / "omniglot.npy").is_file() else "unknown"
data_meta["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
run_meta["status"] = "completed" if status == 0 else "failed"
run_meta["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
run_meta["exit_code"] = status
result_files = [name for name in ("training_cost.json", "eval/results.json") if (run_dir / name).is_file()]
if result_files:
    import hashlib
    run_meta["result_files"] = result_files
    run_meta["result_sha256"] = {
        name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        for name in result_files
    }
for name, payload in ((data_meta_path, data_meta), (run_meta_path, run_meta)):
    name.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

if [[ "$STATUS" -ne 0 ]]; then
  echo "Omniglot run failed (exit=$STATUS); see $LOG_FILE" >&2
  exit "$STATUS"
fi

echo "Omniglot smoke/full run completed: $RUN_DIR"
