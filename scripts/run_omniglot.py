#!/usr/bin/env python3
"""Run the PyTorch HyperTransformer Omniglot reference experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
NUM_WAY = 20
TRAIN_CLASSES = [0, 1149]
VALIDATION_CLASSES = [1150, 1199]
TEST_CLASSES = [1200, 1622]


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def _path(value: str | Path, *, base: Path = ROOT) -> Path:
    result = Path(value).expanduser()
    return (base / result).resolve() if not result.is_absolute() else result.resolve()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run HyperTor's PyTorch port of the original HyperTransformer "
            "Omniglot experiment. The default protocol is 5-shot."
        )
    )
    default_mode = os.environ.get("OMNIGLOT_MODE", "full")
    if default_mode not in {"smoke", "full"}:
        parser.error("OMNIGLOT_MODE must be 'smoke' or 'full'")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("smoke", "full"),
        default=default_mode,
        help="full runs the upstream 4M-step schedule (default); smoke runs a short validation.",
    )
    parser.add_argument(
        "--shot",
        type=int,
        choices=(1, 5),
        default=_env_int("OMNIGLOT_SHOT", 5),
        help="N-way K-shot protocol (default: 5).",
    )
    parser.add_argument(
        "--python",
        default=os.environ.get("HYPERTOR_PYTHON") or sys.executable,
        help="Python interpreter for training/evaluation subprocesses.",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("OMNIGLOT_DATA_DIR", str(ROOT / "data/omniglot")),
        help="Directory containing or receiving omniglot.npy.",
    )
    parser.add_argument(
        "--result-root",
        default=os.environ.get(
            "OMNIGLOT_RESULT_ROOT", str(ROOT / "results/omniglot/runs")
        ),
        help="Parent directory for timestamped experiment outputs.",
    )
    parser.add_argument(
        "--run-dir",
        default=os.environ.get("OMNIGLOT_RUN_DIR"),
        help="Optional explicit output directory (must be empty if it exists).",
    )
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--eval-tasks", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument(
        "--gpus",
        default="visible",
        help="GPU selection passed to HyperTor (default: preserve CUDA_VISIBLE_DEVICES).",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail if CUDA is unavailable. Automatically enabled in full mode.",
    )
    args = parser.parse_args(argv)
    if args.shot not in (1, 5):
        parser.error("OMNIGLOT_SHOT must be 1 or 5")
    return args


def _mode_defaults(mode: str) -> dict[str, int]:
    if mode == "full":
        defaults = {
            "train_steps": 4_000_000,
            "save_every": 50_000,
            "eval_tasks": 1024,
            "eval_batches": 16,
            "eval_batch_size": 100,
        }
    else:
        defaults = {
            "train_steps": 2,
            "save_every": 1,
            "eval_tasks": 5,
            "eval_batches": 1,
            "eval_batch_size": 40,
        }
    env_names = {
        "train_steps": "OMNIGLOT_TRAIN_STEPS",
        "save_every": "OMNIGLOT_SAVE_EVERY",
        "eval_tasks": "OMNIGLOT_EVAL_TASKS",
        "eval_batches": "OMNIGLOT_EVAL_BATCHES",
        "eval_batch_size": "OMNIGLOT_EVAL_BATCH_SIZE",
    }
    return {
        key: _env_int(env_names[key], value)
        for key, value in defaults.items()
    }


def _resolve_run_settings(args: argparse.Namespace) -> dict[str, int]:
    settings = _mode_defaults(args.mode)
    for key in settings:
        override = getattr(args, key)
        if override is not None:
            settings[key] = int(override)
    if settings["train_steps"] < 1:
        raise ValueError("--train-steps must be positive")
    if settings["save_every"] < 1:
        raise ValueError("--save-every must be positive")
    if settings["eval_tasks"] < 1 or settings["eval_batches"] < 1:
        raise ValueError("--eval-tasks and --eval-batches must be positive")
    if settings["eval_batch_size"] < NUM_WAY:
        raise ValueError(f"--eval-batch-size must be at least {NUM_WAY}")
    if settings["eval_batch_size"] % NUM_WAY:
        raise ValueError(
            f"--eval-batch-size must be divisible by {NUM_WAY} "
            "to keep the query set class-balanced"
        )
    return settings


def _build_commands(
    args: argparse.Namespace,
    settings: dict[str, int],
    run_dir: Path,
    data_dir: Path,
) -> tuple[list[str], list[str], dict[str, int]]:
    shot = int(args.shot)
    support_samples = NUM_WAY * shot

    # These are the official Google Research recipes:
    # 1-shot: 20 Support + 60 training Query samples.
    # 5-shot: 100 Support + 100 training Query samples.
    train_query_samples = 60 if shot == 1 else 100
    sample_counts = {
        "num_labels": NUM_WAY,
        "samples_transformer": support_samples,
        "samples_cnn": train_query_samples,
        "eval_batch_size": settings["eval_batch_size"],
    }

    common_args = [
        "--train_dataset=omniglot:0-1149",
        "--test_dataset=omniglot:1200-1622",
        "--eval_datasets=omniglot",
        f"--data_numpy_dir={data_dir}",
        "--image_size=28",
        f"--num_labels={NUM_WAY}",
        f"--samples_transformer={support_samples}",
        f"--samples_cnn={train_query_samples}",
        "--balanced_batches=true",
        "--per_label_augmentation=true",
        "--random_rotate_by_90=true",
        "--test_random_rotate_by_90=false",
        "--shuffle_labels_seed=2022",
        "--smooth_probability=0.0",
        "--negate_probability=0.0",
        "--test_smooth_probability=0.0",
        "--test_negate_probability=0.0",
        "--cnn_model_name=maxpool-4-layer",
        "--num_layerwise_features=8",
        "--default_num_channels=8",
        "--optimizer=sgd",
        "--learning_rate=0.02",
        "--learning_momentum=0.0",
        "--learning_rate_decay_steps=100000",
        "--learning_rate_decay_rate=0.95",
        "--lw_key_query_dim=1.0",
        "--lw_value_dim=1.0",
        "--lw_inner_dim=1.0",
        "--lw_weight_allocation=output",
        "--lw_use_nonlinear_feature=false",
        "--lw_generate_bias=false",
        "--lw_generate_bn=false",
        "--use_decoder=false",
        "--add_trainable_weights=false",
        "--embedding_dim=32",
        "--num_layers=3",
        "--heads=2",
        "--kernel_size=3",
        "--stride=1",
        "--shared_feature_extractor=4-layer",
        "--shared_input_dim=1",
        "--shared_features_dim=32",
        "--shared_feature_extractor_padding=same",
        "--layerwise_generator=joint",
        "--dropout_rate=0.0",
        "--use_darkflow=false",
        "--use_variable_proto=false",
        "--pcap_train_fraction=0.0",
        "--pcap_adaptive_query=false",
        f"--gpus={args.gpus}",
        "--experiment_seed=2022",
        "--eval_seed=2022",
        f"--train_log_dir={run_dir}",
    ]
    if args.mode == "full" or args.require_cuda:
        common_args.append("--require_cuda=true")

    python = str(args.python)
    train_command = [
        python,
        "-m",
        "hypertor.train",
        *common_args,
        f"--train_steps={settings['train_steps']}",
        f"--steps_between_saves={settings['save_every']}",
    ]
    eval_command = [
        python,
        "-m",
        "hypertor.evaluate",
        *common_args,
        f"--train_steps={settings['train_steps']}",
        f"--eval_batch_size={settings['eval_batch_size']}",
        f"--num_task_evals={settings['eval_tasks']}",
        f"--num_eval_batches={settings['eval_batches']}",
        "--eval_once=true",
    ]
    return train_command, eval_command, sample_counts


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_run_files(
    run_dir: Path,
    data_dir: Path,
    args: argparse.Namespace,
    settings: dict[str, int],
    train_command: list[str],
    eval_command: list[str],
    sample_counts: dict[str, int],
) -> tuple[Path, Path, Path]:
    commands_path = run_dir / "commands.sh"
    commands_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"cd -- {shlex.quote(str(ROOT))}\n\n"
        "# Training command\n"
        + shlex.join(train_command)
        + "\n\n# Evaluation command\n"
        + shlex.join(eval_command)
        + "\n",
        encoding="utf-8",
    )
    commands_path.chmod(0o755)

    shot = int(args.shot)
    query_per_class_train = sample_counts["samples_cnn"] // NUM_WAY
    query_per_class_eval = settings["eval_batch_size"] // NUM_WAY
    config = {
        "mode": args.mode,
        "shot": shot,
        "n_way": NUM_WAY,
        "support_per_class": shot,
        "query_per_class_train": query_per_class_train,
        "query_per_class_eval": query_per_class_eval,
        "samples_transformer": sample_counts["samples_transformer"],
        "samples_cnn_train": sample_counts["samples_cnn"],
        "eval_batch_size": settings["eval_batch_size"],
        "train_steps": settings["train_steps"],
        "eval_tasks": settings["eval_tasks"],
        "eval_batches": settings["eval_batches"],
        "optimizer": "SGD",
        "learning_rate": 0.02,
        "learning_momentum": 0.0,
        "learning_rate_decay": {"steps": 100000, "rate": 0.95},
        "experiment_seed": 2022,
        "eval_seed": 2022,
        "shuffle_labels_seed": 2022,
        "random_rotate_by_90": True,
        "test_random_rotate_by_90": False,
        "image_size": 28,
        "normalization": "pixel / 128.0 - 1.0",
    }
    manifest = {
        "schema": "hypertor.experiment-manifest",
        "schema_version": 1,
        "method": f"HyperTransformer-PyTorch reference validation ({shot}-shot)",
        "dataset": "omniglot",
        "config": config,
        "model_input": {
            "type": "grayscale character image",
            "channels": 1,
            "shape": [1, 28, 28],
            "normalization": config["normalization"],
        },
        "split": {
            "train_classes": TRAIN_CLASSES,
            "validation_classes": VALIDATION_CLASSES,
            "test_classes": TEST_CLASSES,
        },
    }
    run_metadata = {
        "schema": "hypertor.run-metadata",
        "schema_version": 1,
        "status": "started",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": manifest["method"],
        "dataset": "omniglot",
        "python": str(args.python),
        "python_version": platform.python_version(),
        "commands_file": "commands.sh",
        "manifest_file": "manifest.json",
        "data_metadata_file": "data_metadata.json",
        "config": config,
    }
    data_metadata = {
        "schema": "hypertor.data-metadata",
        "schema_version": 1,
        "dataset": "omniglot",
        "data_status": "pending",
        "cache_root": str(data_dir),
        "expected_classes": 1623,
        "expected_samples_per_class": 20,
        "expected_source_image_size": 105,
        "resized_image_size": 28,
        "class_order": (
            "provided upstream cache when present; otherwise torchvision "
            "background then evaluation, sorted character order per split"
        ),
        "split": manifest["split"],
        "model_input": manifest["model_input"],
    }

    manifest_path = run_dir / "manifest.json"
    run_metadata_path = run_dir / "run_metadata.json"
    data_metadata_path = run_dir / "data_metadata.json"
    _write_json(manifest_path, manifest)
    _write_json(run_metadata_path, run_metadata)
    _write_json(data_metadata_path, data_metadata)
    return run_metadata_path, data_metadata_path, manifest_path


def _run_logged(command: list[str], log_path: Path, phase: str) -> int:
    print(f"[OMNIGLOT] Starting {phase}: {shlex.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert process.stdout is not None
        with log_path.open("a", encoding="utf-8") as log_file:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise


def _finalize_metadata(
    run_dir: Path,
    data_dir: Path,
    run_metadata_path: Path,
    data_metadata_path: Path,
    exit_code: int,
) -> None:
    run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    data_metadata = json.loads(data_metadata_path.read_text(encoding="utf-8"))
    cache_metadata_path = data_dir / "omniglot_metadata.json"
    cache_path = data_dir / "omniglot.npy"
    if cache_metadata_path.is_file():
        source_metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
        data_metadata["data_status"] = "available"
        data_metadata["source_metadata"] = source_metadata
        data_metadata["class_order"] = source_metadata.get(
            "class_order", data_metadata["class_order"]
        )
        for key in ("classes", "samples_per_class", "image_shape", "image_shapes"):
            if key in source_metadata:
                data_metadata[key] = source_metadata[key]
    else:
        data_metadata["data_status"] = "available" if cache_path.is_file() else "unknown"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    data_metadata["updated_at"] = now
    run_metadata["status"] = "completed" if exit_code == 0 else "failed"
    run_metadata["finished_at"] = now
    run_metadata["exit_code"] = int(exit_code)

    result_files = [
        name
        for name in ("training_cost.json", "eval/results.json")
        if (run_dir / name).is_file()
    ]
    if result_files:
        run_metadata["result_files"] = result_files
        run_metadata["result_sha256"] = {
            name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
            for name in result_files
        }
    _write_json(data_metadata_path, data_metadata)
    _write_json(run_metadata_path, run_metadata)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = _resolve_run_settings(args)
    data_dir = _path(args.data_dir)
    result_root = _path(args.result_root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        _path(args.run_dir)
        if args.run_dir
        else result_root / f"{args.mode}_{args.shot}shot_{stamp}"
    )

    if run_dir.exists() and (
        not run_dir.is_dir() or any(run_dir.iterdir())
    ):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {run_dir}")
    data_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_command, eval_command, sample_counts = _build_commands(
        args, settings, run_dir, data_dir
    )
    run_metadata_path, data_metadata_path, _ = _write_run_files(
        run_dir,
        data_dir,
        args,
        settings,
        train_command,
        eval_command,
        sample_counts,
    )
    log_path = run_dir / "experiment.log"
    log_path.write_text(
        f"[OMNIGLOT] mode={args.mode} shot={args.shot} run_dir={run_dir}\n"
        f"[OMNIGLOT] cache_dir={data_dir}\n"
        f"[OMNIGLOT] Python={args.python}\n",
        encoding="utf-8",
    )

    print(
        f"[OMNIGLOT] protocol={args.shot}-shot/{NUM_WAY}-way "
        f"support={args.shot}/class train_query={sample_counts['samples_cnn'] // NUM_WAY}/class "
        f"eval_query={settings['eval_batch_size'] // NUM_WAY}/class",
        flush=True,
    )
    try:
        subprocess.run(
            [
                str(args.python),
                "-c",
                (
                    "import torch, torchvision, tensorboard; "
                    "print('[OMNIGLOT] torch=' + torch.__version__ + "
                    "' torchvision=' + torchvision.__version__ + "
                    "' tensorboard=' + tensorboard.__version__)"
                ),
            ],
            cwd=ROOT,
            check=True,
        )
        status = _run_logged(train_command, log_path, "meta-training")
        if status == 0:
            status = _run_logged(eval_command, log_path, "episodic evaluation")
    except KeyboardInterrupt:
        print("[OMNIGLOT] Interrupted by user.", file=sys.stderr, flush=True)
        status = 130
    except subprocess.CalledProcessError as error:
        status = int(error.returncode or 1)
    finally:
        _finalize_metadata(
            run_dir,
            data_dir,
            run_metadata_path,
            data_metadata_path,
            locals().get("status", 1),
        )

    if status != 0:
        print(
            f"[OMNIGLOT] Run failed (exit={status}); see {log_path}",
            file=sys.stderr,
        )
        return status
    print(f"[OMNIGLOT] {args.mode} {args.shot}-shot run completed: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
