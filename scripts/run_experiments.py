from __future__ import annotations

import argparse
import csv
import dataclasses
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import platform
import socket
import time
from datetime import datetime

LOG = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cicdarknet", "tcub", "safesurf2025", "sc")
TABLES = (
    "main",
    "tcpaug",
    "vp",
    "vp_context",
    "seqlen",
    "component",
    "cost",
    "efficiency",
    "auxiliary",
)
DATA_PATHS = {
    "cicdarknet": "ISCX-Tor-NonTor-2017/Tor",
    "tcub": "darknet-dataset-2020/tor",
    "safesurf2025": "SafeSurf-Darknet-2025/Tor",
    "sc": "SC/TOR",
}
DATASET_CLASS_IDS = {
    "cicdarknet": tuple(range(8)),
    "tcub": tuple(range(8)),
    "safesurf2025": (0, 1, 2, 3, 5, 6, 7),
    "sc": (0, 1, 2, 3, 5, 6, 7),
}
LABELS = {d: "0-7" for d in DATASETS}
LABELS["safesurf2025"] = "0-3,5-7"
LABELS["sc"] = "0-3,5-7"
DISPLAY = (
    r"\textsc{CICDarknet}",
    r"\textsc{Tcub}",
    r"\textsc{SafeSurf2025}",
    r"\textsc{Sc}",
)
AUGS = ("NoAug", "SimAll", "SimLoss", "SimNagle", "SimShift")
AUX = ("random_selection", "shuffled_fp_guided_selection", "fp_guided_selection")
COMPARISON_UNAVAILABLE = {
    "HyperTransformer": (
        "The checkout contains only data/exps/HyperTransformer/README.md; "
        "there is no runnable adapter or launcher."
    )
}
AUGMENTATION_FLAGS = {
    "SimAll": ("--nagle", "--shift", "--loss"),
    "SimLoss": ("--no-nagle", "--no-shift", "--loss"),
    "SimNagle": ("--nagle", "--no-shift", "--no-loss"),
    "SimShift": ("--no-nagle", "--shift", "--no-loss"),
}
MAX_PROB_REMOVE_UNLABELED = 0.7
US = (1, 2, 3, 4, 6, 9)
SHOTS = (5, 10, 20)
LENGTHS = (16, 32, 64, 128, 256)
EFFICIENCY_SHOT = 10
COMPONENTS = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)


class Tee:
    """Write console output to both the original stream and a log file."""

    def __init__(self, console, logfile):
        self.console = console
        self.logfile = logfile

    def write(self, value):
        self.console.write(value)
        self.logfile.write(value)
        self.logfile.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.logfile.flush()

    def isatty(self):
        return self.console.isatty()

    @property
    def encoding(self):
        return getattr(self.console, "encoding", "utf-8")


def start_batch_logging(args):
    args.log_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    suffix = 0
    while True:
        tail = f"_{suffix}" if suffix else ""
        log_path = args.log_root / f"run_experiments_{stamp}{tail}.log"
        command_path = args.log_root / f"run_experiments_{stamp}{tail}.commands.txt"
        if command_path.exists():
            suffix += 1
            continue
        try:
            handle = log_path.open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            suffix += 1
        else:
            break

    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(old_stdout, handle)
    sys.stderr = Tee(old_stderr, handle)

    invocation = shlex.join(
        [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    )
    environment_lines = []
    for name in (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CONDA_PREFIX",
        "VIRTUAL_ENV",
        "CUDA_VISIBLE_DEVICES",
        "PYTHONPATH",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "CUBLAS_WORKSPACE_CONFIG",
    ):
        if name in os.environ:
            environment_lines.append(f"export {name}={shlex.quote(os.environ[name])}")
    command_path.write_text(
        "HyperTor experiment launcher command:\n"
        + invocation
        + "\n\nRelevant environment:\n"
        + ("\n".join(environment_lines) if environment_lines else "(none recorded)")
        + "\n\nTraining/evaluation subcommands are executed internally.\n",
        encoding="utf-8",
    )
    print(f"[LOG] batch log: {log_path}", flush=True)
    print(f"[LOG] launcher command: {invocation}", flush=True)
    print(f"[LOG] cwd={Path.cwd()} host={socket.gethostname()}", flush=True)
    print(
        f"[LOG] python={sys.executable} version={platform.python_version()}", flush=True
    )
    return handle, old_stdout, old_stderr, command_path


def stop_batch_logging(context):
    handle, old_stdout, old_stderr, _ = context
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout, sys.stderr = old_stdout, old_stderr
    handle.close()


COMPARISON_LAUNCHERS = {
    "MAML": "run_maml_all.sh",
    "ProtoNet": "run_protonet_all.sh",
    "MetaRockETC": "run_metarocketc_all.sh",
    "LEXNet": "run_lexnet_all.sh",
    "NetMamba": "run_netmamba_byte_all.sh",
    "NetMambaPlus": "run_netmambaplus_all.sh",
}
SUPERVISED_METHODS = ("lexnet", "netmamba", "netmambaplus")


def pyenv_python(environment):
    """Return the named pyenv virtualenv interpreter without resolving symlinks."""
    env_names = {
        "netmamba": ("NETMAMBA_PYTHON",),
        "netmambaplus": ("NETMAMBAPLUS_PYTHON",),
    }
    for variable in env_names.get(environment, (f"{environment.upper()}_PYTHON",)):
        override = os.environ.get(variable)
        if override:
            return os.path.abspath(os.path.expanduser(override))
    pyenv_root = Path(os.environ.get("PYENV_ROOT") or "~/.pyenv").expanduser()
    interpreter = pyenv_root / "versions" / environment / "bin" / "python"
    # Keep the pyenv virtualenv path itself. Path.resolve() follows pyenv's
    # symlinks and can turn this into the base interpreter, bypassing packages.
    return os.path.abspath(interpreter)


def resolve_hypertor_python(override=None):
    """Resolve the HyperTor Poetry interpreter used by the generated commands."""
    if override:
        return os.path.abspath(os.path.expanduser(str(override)))
    for variable in ("HYPERTOR_PYTHON", "LEXNET_PYTHON"):
        if os.environ.get(variable):
            return os.path.abspath(os.path.expanduser(os.environ[variable]))
    try:
        result = subprocess.run(
            ["poetry", "-C", str(ROOT), "env", "info", "--executable"],
            check=True,
            capture_output=True,
            text=True,
        )
        candidate = result.stdout.strip().splitlines()[-1]
        if candidate:
            return os.path.abspath(os.path.expanduser(candidate))
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        pass
    # A dry-run remains usable on machines without Poetry installed. In that
    # case the caller should invoke this script through `poetry run` or pass
    # --python explicitly; the selected interpreter is recorded in the plan.
    LOG.warning(
        "[PYTHON ENV] Could not resolve this checkout's Poetry interpreter; "
        "using the current interpreter %s. Invoke with `poetry run` or pass --python "
        "if this is not the HyperTor Poetry environment.",
        sys.executable,
    )
    return os.path.abspath(sys.executable)


def gpu_pool(args):
    """Return the physical GPU IDs used for round-robin command allocation."""
    if args.gpu == "-1":
        return ["-1"]
    raw = args.gpus if args.gpus else [args.gpu]
    values = [part.strip() for item in raw for part in str(item).split(",")]
    if not values or any(not value.isdigit() for value in values):
        raise ValueError("--gpus must contain nonnegative CUDA device indices")
    if len(values) != len(set(values)):
        raise ValueError("--gpus must not contain duplicate device indices")
    return values


def gpu_lock_path(args, device):
    """Return a per-user lock shared by all generated batches for a GPU."""
    if device is None or str(device) == "-1":
        return None
    cache_home = Path(
        os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    ).expanduser()
    return cache_home / "hypertor" / "gpu_locks" / f"gpu_{device}.lock"


def command_gpu_plan(args, cells):
    """Assign each generated process a GPU, balancing across all datasets."""
    devices = gpu_pool(args)
    cursor = 0
    assigned = {}
    available = {
        dataset: {
            table
            for (table, _, _), runs in cells.items()
            if any(run.dataset == dataset for run in runs)
        }
        for dataset in args.datasets
    }

    def allocate(key):
        nonlocal cursor
        if devices == ["-1"]:
            assigned[key] = "-1"
            return
        assigned[key] = devices[cursor % len(devices)]
        cursor += 1

    for dataset in args.datasets:
        for table in dict.fromkeys(args.tables):
            if table in available[dataset]:
                allocate(("ablation", dataset, table))
        for model in COMPARISON_LAUNCHERS:
            if args.gpu == "-1" and model in ("NetMamba", "NetMambaPlus"):
                assigned[("baseline", dataset, model)] = None
            else:
                allocate(("baseline", dataset, model))
        if args.include_supervised:
            for method in SUPERVISED_METHODS:
                if args.gpu == "-1" and method in ("netmamba", "netmambaplus"):
                    assigned[("supervised", dataset, method)] = None
                else:
                    allocate(("supervised", dataset, method))
    return assigned


def comparison_commands(args, cfg):
    """Render baseline launcher invocations without opening PCAPs or running jobs."""
    path_specs = {}
    batchable = True
    label_maps = set()
    for dataset in args.datasets:
        pcap, labels, label_map, _, _ = path_for(
            args, cfg, Run(dataset, args.k, args.seq_len)
        )
        expected_pcap = (
            (args.data_root / "_traces" / "_raw" / DATA_PATHS[dataset])
            .expanduser()
            .resolve()
        )
        if pcap != expected_pcap or labels != LABELS[dataset]:
            batchable = False
        label_maps.add(label_map)
        path_specs[dataset] = (pcap, labels, label_map)

    if len(label_maps) > 1:
        batchable = False

    # Always emit one launcher per dataset.  This keeps each generated command
    # file independently runnable and prevents one dataset's failure/cache from
    # obscuring another dataset's run.  For the repository's default path layout,
    # retain the original empty DATA_PCAP_DIR/CLASS_LABELS overrides; custom
    # paths-config entries are still emitted explicitly per dataset.
    common_label_map = next(iter(label_maps)) if len(label_maps) == 1 else ""

    hypertor_python = args.python or sys.executable
    for dataset in args.datasets:
        selected_datasets = [dataset]
        if batchable:
            pcap, labels, label_map = "", "", common_label_map
        else:
            pcap, labels, label_map = path_specs[dataset]
        scope = dataset

        for model, launcher in COMPARISON_LAUNCHERS.items():
            model_root = ROOT / "data" / "exps" / model
            env = {
                "HYPERTOR_ROOT": str(ROOT),
                "DATA_ROOT": str(args.data_root),
                "CACHE_ROOT": str(args.cache_root),
                "RESULT_ROOT": str(args.result_root / "comparisons" / model),
                "DATASETS": " ".join(selected_datasets),
                "DATA_PCAP_DIR": str(pcap),
                "CLASS_LABELS": labels,
                "LABEL_MAP": label_map,
                "LABEL_MAP_ROOT": "",
                "SHOTS": " ".join(
                    map(str, args.comparison_shots or list(SHOTS))
                ),
                "SEEDS": " ".join(map(str, args.seeds)),
                "AUGS": "no_aug" if model == "NetMamba" else "no_aug aug",
                "CUDA_VISIBLE_DEVICES": args.gpu if args.gpu != "-1" else "",
                "PYTHON": hypertor_python,
                "SAMPLES_PER_LABEL": str(args.samples_per_label),
                "Q_QUERY": str(args.q),
                "ADAPTIVE_QUERY": str(int(args.adaptive_query)),
                "TRAIN_FRACTION": str(args.train_fraction),
                "SPLIT_SEED": str(args.split_seed),
                "INCLUDE_UDP": str(int(args.include_udp)),
                "PCAP_FLOW_MODE": comparison_flow_mode(args, model),
                "PCAP_DEDUPLICATE": "1",
                "IDLE_TIMEOUT": str(args.idle_timeout),
                "RECURSIVE": str(int(args.recursive)),
            }
            flags = [
                "--eval-episodes",
                str(args.eval_episodes),
                "--eval-seed",
                str(args.eval_seed),
            ]
            if args.n_way is not None:
                flags += ["--n-way", str(args.n_way)]
            if args.gpu == "-1":
                flags += ["--device", "cpu"]
            if model in ("NetMamba", "NetMambaPlus"):
                env.update(
                    NETMAMBA_ROOT=str(model_root),
                    MIN_FLOW_PACKETS=str(args.drop_seq_len),
                    PCAP_SAMPLING_SEED=str(args.sampling_seed),
                )
                # Each model has a different official checkpoint. Do not reuse
                # a global CHECKPOINT variable intended for another architecture.
                env["CHECKPOINT"] = os.environ.get(
                    "NETMAMBA_PLUS_CHECKPOINT"
                    if model == "NetMambaPlus"
                    else "NETMAMBA_CHECKPOINT",
                    str(
                        model_root
                        / (
                            "fuse3_mamba_pretrain.pth"
                            if model == "NetMambaPlus"
                            else "pre-train.pth"
                        )
                    ),
                )
                flags += [
                    "--val-episodes",
                    str(args.val_episodes if args.val_fraction else 0),
                    "--capacity-val-fraction",
                    "0.0",
                ]
                if model == "NetMambaPlus":
                    netmambaplus_python = pyenv_python("netmambaplus")
                    env.update(
                        # The cache/preparation adapter imports HyperTor and
                        # must run in Poetry; only the upstream NetMamba+ model
                        # process belongs in its dedicated pyenv environment.
                        PYTHON=hypertor_python,
                        HYPERTOR_PYTHON=hypertor_python,
                        NETMAMBAPLUS_PYTHON=netmambaplus_python,
                        NETMAMBA_PYTHON=netmambaplus_python,  # legacy launcher alias
                        PACKET_LIMIT="256",
                        # This adapter has no independent Train-only fine-tune
                        # stage. Its Support/Query pools are Validation/Test, so
                        # the clean-only protocol makes augmentation N/A.
                        AUGS="no_aug",
                    )
                else:
                    netmamba_python = pyenv_python("netmamba")
                    env["PYTHON"] = netmamba_python
                    env["NETMAMBA_PYTHON"] = netmamba_python
            else:
                flags += [
                    "--val-fraction",
                    str(args.val_fraction),
                    "--val-every",
                    str(args.val_every),
                    "--val-episodes",
                    str(args.val_episodes),
                    "--drop-seq-len",
                    str(args.drop_seq_len),
                ]
                if model == "LEXNet":
                    env["LEXNET_ROOT"] = str(model_root)
                    flags += ["--data-seed", str(args.sampling_seed)]
                else:
                    baseline_height = 2 if model == "MetaRockETC" else 3
                    flags += [
                        "--height",
                        str(baseline_height),
                        "--seq-len",
                        str(args.seq_len),
                        "--pcap-sampling-seed",
                        str(args.sampling_seed),
                    ]
                    if model == "ProtoNet":
                        env["EASYFSL_ROOT"] = str(model_root)
                    elif model == "MetaRockETC":
                        env["METAROCKETC_ROOT"] = str(model_root)

            # Use the same selected TCP transformation and source-Flow budget
            # for compatible packet-sequence baselines. NoAug remains clean
            # because each adapter gates these flags behind --tcp-aug.
            if model in ("MAML", "ProtoNet", "MetaRockETC"):
                flags += [
                    "--simulation-samples-perclass",
                    str(args.simulation_samples),
                    "--simulation-views-per-flow",
                    str(args.comparison_aug_variants),
                    *AUGMENTATION_FLAGS[args.full_aug],
                ]
            elif model == "LEXNet":
                flags += [
                    "--aug-variants",
                    str(args.comparison_aug_variants),
                    *AUGMENTATION_FLAGS[args.full_aug],
                ]

            command = ["bash", str(model_root / launcher), *flags]
            yield scope, model, env, command


def supervised_commands(args, cfg, dataset):
    """Render one standard-supervised baseline command per method/dataset."""
    pcap, labels, label_map, _, _ = path_for(
        args, cfg, Run(dataset, args.k, args.seq_len)
    )
    hypertor_python = args.python or sys.executable
    netmamba_python = pyenv_python("netmamba")
    netmambaplus_python = pyenv_python("netmambaplus")
    for method in SUPERVISED_METHODS:
        env = {
            "HYPERTOR_ROOT": str(ROOT),
            "DATA_ROOT": str(args.data_root),
            "CACHE_ROOT": str(args.cache_root),
            "RESULT_ROOT": str(args.result_root / "supervised"),
            "METHODS": method,
            "DATASETS": dataset,
            "SEEDS": " ".join(map(str, args.seeds)),
            "DATA_PCAP_DIR": str(pcap),
            "CLASS_LABELS": labels,
            "LABEL_MAP": label_map,
            "LABEL_MAP_ROOT": "",
            # Poetry is used for HyperTor preprocessing and supervised LEXNet.
            "HYPERTOR_PYTHON": hypertor_python,
            "LEXNET_PYTHON": hypertor_python,
            # The two upstream Mamba models each have their own pyenv.
            "NETMAMBA_PYTHON": netmamba_python,
            "NETMAMBAPLUS_PYTHON": netmambaplus_python,
            "TRAIN_FRACTION": str(args.train_fraction),
            "VAL_FRACTION": str(args.val_fraction),
            "SPLIT_SEED": str(args.split_seed),
            "SAMPLES_PER_LABEL": str(args.samples_per_label),
            "PCAP_SAMPLING_SEED": str(args.sampling_seed),
            "MIN_FLOW_PACKETS": str(args.drop_seq_len),
            "PACKET_LIMIT": "256",
            "IDLE_TIMEOUT": str(args.idle_timeout),
            "INCLUDE_UDP": str(int(args.include_udp)),
            "PCAP_FLOW_MODE": args.pcap_flow_mode,
            "PCAP_DEDUPLICATE": "1",
            "RECURSIVE": str(int(args.recursive)),
            "FINGERPRINT": "stat",
            "CUDA_VISIBLE_DEVICES": args.gpu if args.gpu != "-1" else "",
            "LEXNET_DEVICE": "cpu" if args.gpu == "-1" else "cuda:0",
        }
        command = ["bash", str(ROOT / "data/exps/supervised/run_supervised_all.sh")]
        yield method, env, command


def _invocation_for_dataset(
    argv, dataset, table, *, python=None, gpu=None, gpu_lock_file=None
):
    """Keep launcher flags, selecting exactly one dataset, table and GPU."""
    rewritten = []
    index = 0
    while index < len(argv):
        value = argv[index]
        option = value.split("=", 1)[0]
        if value in ("--dry-run", "--include-supervised"):
            index += 1
            continue
        if option in ("--datasets", "--tables", "--gpus", "--gpu-lock-file") or (
            option == "--gpu" and gpu is not None
        ) or (option == "--python" and python is not None):
            index += 1
            if "=" not in value and option not in ("--gpu", "--python"):
                while index < len(argv) and not argv[index].startswith("-"):
                    index += 1
            elif "=" not in value:
                index += 1
            continue
        rewritten.append(value)
        index += 1

    rewritten.extend(("--tables", table, "--datasets", dataset))
    if gpu is not None:
        rewritten.extend(("--gpu", str(gpu)))
    if gpu_lock_file is not None:
        rewritten.extend(("--gpu-lock-file", str(gpu_lock_file)))
    if python is not None:
        rewritten.extend(("--python", str(python)))
    if "--adaptive-query" not in rewritten and "--no-adaptive-query" not in rewritten:
        rewritten.append("--adaptive-query")
    return [python or sys.executable, str(Path(__file__).resolve()), *rewritten]


def _dataset_command_file(path, dataset):
    """Return a stable per-dataset filename next to the command manifest."""
    suffix = ".commands.txt"
    stem = path.name[: -len(suffix)] if path.name.endswith(suffix) else path.stem
    return path.with_name(f"{stem}_{dataset}{suffix}")


def comparison_flow_mode(args, model):
    if model == "NetMamba" and args.pcap_flow_mode == "darkflow":
        return "cicflowmeter"
    return args.pcap_flow_mode


def comparison_split_tag(args, model):
    """Reconstruct the split-directory tag used by each baseline launcher."""
    train = str(args.train_fraction).replace(".", "p")
    idle = str(args.idle_timeout).replace(".", "p")
    if model == "NetMamba":
        protocol_suffix = "backendscapy_heldout_val_v7"
    elif model == "NetMambaPlus":
        protocol_suffix = "flow_disjoint_support_query_val_v7"
        if args.pcap_flow_mode == "darkflow":
            protocol_suffix = "seqdarkflow_v3_" + protocol_suffix
    else:
        protocol_suffix = "clean_support_query_val_v6"

    tag = (
        f"samples{args.samples_per_label}_train{train}_split{args.split_seed}"
        f"_flow{comparison_flow_mode(args, model)}_idle{idle}_udp{int(args.include_udp)}"
        f"_dedup1_{protocol_suffix}"
    )
    if args.q != 15:
        tag += f"_q{args.q}"
    if args.adaptive_query:
        tag += f"_adaptivekq{args.q}_samples{args.samples_per_label}"
    return tag


def comparison_result_dir(args, model, dataset, shot, aug, seed):
    """Return the exact result directory emitted by a comparison launcher."""
    aug_dir = "no_aug" if model == "NetMamba" else aug
    return (
        args.result_root
        / "comparisons"
        / model
        / dataset
        / f"{shot}shot"
        / aug_dir
        / comparison_split_tag(args, model)
        / f"seed{seed}"
    )


def read_comparison_result(path, model, dataset, shot, aug, seed):
    """Read and validate one completed baseline result."""
    try:
        result = json.loads((Path(path) / "results.json").read_text(encoding="utf-8"))
        if result.get("dataset") != dataset or int(result.get("k_shot", -1)) != shot:
            return None
        config = result.get("config") or {}
        recorded_seed = config.get("seed")
        if recorded_seed is not None and int(recorded_seed) != seed:
            return None

        if model != "NetMamba":
            aug_flag = result.get("train_tcp_aug")
            if aug_flag is None:
                aug_flag = result.get("tcp_aug")
            if aug_flag is not None and bool(aug_flag) != (aug == "aug"):
                return None

        accuracy = float(result["accuracy_pct"])
        if not math.isfinite(accuracy) or not 0.0 <= accuracy <= 100.0:
            return None
        return result
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def collect_comparison_results(args):
    """Collect baseline JSON results and average only complete seed groups."""
    values, rows = {}, []
    shots = args.comparison_shots or list(SHOTS)
    metrics = (
        "accuracy_pct",
        "meta_model_params_m",
        "target_params_m",
        "gpu_hours",
        "adaptation_ms",
        "query_ms_per_episode",
        "eval_peak_memory_gb",
    )

    for dataset in args.datasets:
        for model in COMPARISON_LAUNCHERS:
            augments = (
                ("no_aug",)
                if model in ("NetMamba", "NetMambaPlus")
                else ("no_aug", "aug")
            )
            for shot in shots:
                for aug in augments:
                    group = []
                    for seed in args.seeds:
                        run_dir = comparison_result_dir(
                            args, model, dataset, shot, aug, seed
                        )
                        result = read_comparison_result(
                            run_dir, model, dataset, shot, aug, seed
                        )
                        group.append(result)
                        row = {
                            "kind": "baseline",
                            "table": "main",
                            "row": f"{shot}-{aug}",
                            "column": dataset,
                            "dataset": dataset,
                            "model": model,
                            "k": shot,
                            "aug": aug,
                            "vp": "native",
                            "seed": seed,
                            "status": "complete" if result is not None else "missing",
                            "run_dir": str(run_dir),
                        }
                        for metric in metrics:
                            row[metric] = (
                                result.get(metric) if result is not None else None
                            )
                        rows.append(row)

                    if all(result is not None for result in group):
                        summary = {}
                        for metric in metrics:
                            numbers = [result.get(metric) for result in group]
                            if all(
                                isinstance(value, (int, float))
                                and math.isfinite(value)
                                for value in numbers
                            ):
                                summary[metric] = sum(numbers) / len(numbers)
                            else:
                                summary[metric] = None
                        values[model, dataset, shot, aug] = summary
            if model == "NetMambaPlus":
                for shot in shots:
                    for seed in args.seeds:
                        rows.append(
                            {
                                "kind": "baseline",
                                "table": "main",
                                "row": f"{shot}-aug",
                                "column": dataset,
                                "dataset": dataset,
                                "model": model,
                                "k": shot,
                                "aug": "aug",
                                "vp": "native",
                                "seed": seed,
                                "status": "not_applicable",
                                "reason": (
                                    "The native few-shot adapter has no Train-only "
                                    "augmentation stage; Validation/Test Support and Query stay clean."
                                ),
                                "run_dir": "",
                            }
                        )
    return values, rows


def _append_background_job(lines, label, command):
    """Append a nohup job with an isolated log and PID file."""
    safe_label = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in label
    )
    lines.extend(
        [
            f"# Start {label} in the background.",
            f'nohup {shlex.join(command)} > "$LOG_DIR/{safe_label}.log" 2>&1 &',
            "pid=$!",
            f'echo "$pid" > "$LOG_DIR/{safe_label}.pid"',
            f'printf \'[STARTED] {safe_label} pid=%s log=%s\\n\' "$pid" "$LOG_DIR/{safe_label}.log"',
            "",
        ]
    )


def save_dry_run_commands(path, args, cfg, jobs, argv):
    """Write one independently runnable, background command file per dataset."""
    comparison_runs = list(comparison_commands(args, cfg))
    runs_by_dataset = {dataset: [] for dataset in args.datasets}
    for scope, model, env, cmd in comparison_runs:
        runs_by_dataset.setdefault(scope, []).append((model, env, cmd))

    batch_id = path.name.removesuffix(".commands.txt")
    cells = plan(args)
    gpu_assignments = command_gpu_plan(args, cells)
    generated_paths = []
    for dataset in args.datasets:
        dataset_path = _dataset_command_file(path, dataset)
        log_root = args.log_root / "background_runs" / batch_id / dataset
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "# Generated by --dry-run. No PCAPs or models were executed.",
            "# Edit paths/environments for external dependencies and real Mamba weights if needed.",
            "# This file contains only the commands for this dataset.",
            "# Original experiment flags, paths, seeds, shots and model launchers are retained.",
            "# Comparison baselines and HyperTor native PCAP runs use per-class adaptive K/Q when enabled.",
            "# Unlabeled ablation runs set --max_prob_remove_unlabeled=0.7.",
            "# Every enabled experiment is started with nohup in the background.",
            "# Check the per-job .log and .pid files under LOG_DIR.",
            "# Partial CSV/TeX reports are isolated under LOG_DIR/reports/.",
            "# GPU IDs are allocated round-robin across all generated dataset files.",
            "# Commands sharing a physical GPU wait on a common flock; at most one GPU job runs per device.",
            f"# HyperTor/LEXNet Poetry interpreter: {args.python}",
            f"# NetMamba pyenv interpreter: {pyenv_python('netmamba')}",
            f"# NetMambaPlus pyenv interpreter: {pyenv_python('netmambaplus')}",
            f"cd -- {shlex.quote(str(ROOT))}",
            f"LOG_DIR={shlex.quote(str(log_root))}",
            'mkdir -p "$LOG_DIR"',
            "",
            "# Ablation experiments (with manifests and collection)",
        ]
        lock_devices = gpu_pool(args)
        if lock_devices != ["-1"]:
            lock_root = gpu_lock_path(args, lock_devices[0]).parent
            lines.append(f"mkdir -p {shlex.quote(str(lock_root))}")

        # Some manuscript tables are defined only for SC or SafeSurf2025.
        # Do not start commands that would fail with an empty experiment plan.
        available = {
            table
            for (table, _, _), runs in cells.items()
            if any(run.dataset == dataset for run in runs)
        }
        for table in dict.fromkeys(args.tables):
            assigned_gpu = gpu_assignments.get(("ablation", dataset, table), args.gpu)
            lock_file = gpu_lock_path(args, assigned_gpu)
            ablation_command = _invocation_for_dataset(
                argv,
                dataset,
                table,
                python=args.python,
                gpu=assigned_gpu,
                gpu_lock_file=lock_file,
            )
            if not any(
                value == "--pcap-flow-mode" or value.startswith("--pcap-flow-mode=")
                for value in argv
            ):
                ablation_command.extend(("--pcap-flow-mode", args.pcap_flow_mode))
            # Keep checkpoint identity shared, but isolate partial CSV/TeX reports.
            ablation_command.extend(("--report-root", str(log_root / "reports" / table)))
            if table not in available:
                lines.append(f"# {table}: no experiments for {dataset}; not launched.")
                lines.append(
                    f'# nohup {shlex.join(ablation_command)} > "$LOG_DIR/ablation_{table}.log" 2>&1 &'
                )
                lines.append("")
                continue
            _append_background_job(lines, f"ablation_{table}", ablation_command)

        lines.append("# Comparison experiments")
        for model, env, cmd in runs_by_dataset.get(dataset, []):
            env = dict(env)
            assigned_gpu = gpu_assignments.get(("baseline", dataset, model))
            env["CUDA_VISIBLE_DEVICES"] = (
                assigned_gpu if assigned_gpu is not None and assigned_gpu != "-1" else ""
            )
            lock_file = gpu_lock_path(args, assigned_gpu)
            if lock_file is not None:
                env["GPU_LOCK_FILE"] = str(lock_file)
            # Use env(1) so nohup receives a real executable; shell assignment
            # prefixes cannot be placed directly after nohup.
            env_command = [
                "env",
                *(f"{name}={value}" for name, value in env.items()),
            ]
            if lock_file is not None:
                env_command.extend(
                    [
                        "bash",
                        "-c",
                        'flock -x "$GPU_LOCK_FILE" "$@"',
                        "gpu-lock",
                        *cmd,
                    ]
                )
            else:
                env_command.extend(cmd)
            if args.gpu == "-1" and model in ("NetMamba", "NetMambaPlus"):
                lines.append(
                    f"# {model} requires CUDA and is disabled in this CPU plan."
                )
                lines.append("# " + shlex.join(["nohup", *env_command]))
                lines.append("")
                continue
            _append_background_job(lines, model, env_command)

        if args.include_supervised:
            lines.append("# Standard supervised baselines (not few-shot/adaptive-KQ experiments)")
            for method, env, cmd in supervised_commands(args, cfg, dataset):
                assigned_gpu = gpu_assignments.get(("supervised", dataset, method))
                env = dict(env)
                env["CUDA_VISIBLE_DEVICES"] = (
                    assigned_gpu if assigned_gpu is not None and assigned_gpu != "-1" else ""
                )
                if assigned_gpu is None:
                    lines.append(
                        f"# {method} requires CUDA and is disabled in this CPU plan."
                    )
                    lines.append("# " + shlex.join(["nohup", "env", *(f"{k}={v}" for k, v in env.items()), *cmd]))
                    lines.append("")
                    continue
                lock_file = gpu_lock_path(args, assigned_gpu)
                if lock_file is not None:
                    env["GPU_LOCK_FILE"] = str(lock_file)
                env_command = [
                    "env",
                    *(f"{name}={value}" for name, value in env.items()),
                ]
                if lock_file is not None:
                    env_command.extend(
                        [
                            "bash",
                            "-c",
                            'flock -x "$GPU_LOCK_FILE" "$@"',
                            "gpu-lock",
                            *cmd,
                        ]
                    )
                else:
                    env_command.extend(cmd)
                _append_background_job(lines, f"supervised_{method}", env_command)

        lines.extend(
            [
                "# BLOCKED baseline (recorded in experiment_matrix.json):",
                "# HyperTransformer has no runnable adapter/launcher in this checkout.",
                "",
            ]
        )

        dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        generated_paths.append(dataset_path)

    # Keep the historical aggregate .commands.txt path as a small index so
    # existing log discovery remains useful while actual commands are split.
    manifest = [
        "# Generated per-dataset background command files.",
        "# Run one file with: bash <file>",
        "# Each file starts its jobs concurrently; GPU assignments are balanced globally.",
        "# Avoid running too many memory-heavy jobs simultaneously on the same GPU.",
        "",
    ]
    manifest.extend(str(item) for item in generated_paths)
    collect_argv = []
    index = 0
    while index < len(argv):
        value = argv[index]
        option = value.split("=", 1)[0]
        if value in ("--dry-run", "--include-supervised"):
            index += 1
            continue
        if option == "--gpus":
            index += 1
            if "=" not in value:
                while index < len(argv) and not argv[index].startswith("-"):
                    index += 1
            continue
        collect_argv.append(value)
        index += 1
    collect_command = [
        args.python or sys.executable,
        str(Path(__file__).resolve()),
        *collect_argv,
        "--collect-only",
    ]
    manifest.extend(
        [
            "",
            "# After all jobs finish, collect the combined CSV and TeX reports:",
            "# " + shlex.join(collect_command),
        ]
    )
    path.write_text("\n".join(manifest) + "\n", encoding="utf-8")
    return generated_paths


def save_experiment_matrix(path, args, cells, jobs, command_files):
    """Write an auditable per-run matrix for native, baseline and blocked jobs."""
    command_by_dataset = dict(zip(args.datasets, command_files))
    gpu_assignments = command_gpu_plan(args, cells)
    records = []

    for (table, row, column), runs in cells.items():
        for run in runs:
            output = jobs[run][0]
            records.append(
                {
                    "kind": "hypertor",
                    "table": table,
                    "row": row,
                    "column": column,
                    "dataset": run.dataset,
                    "model": "Ours",
                    "k": run.k,
                    "seq_len": run.t,
                    "aug": run.aug,
                    "vp": run.vp,
                    "aux": run.aux,
                    "u": run.u,
                    "profile": run.profile,
                    "seed": run.seed,
                    "status": "scheduled",
                    "reason": "",
                    "run_dir": str(output),
                    "command_file": str(command_by_dataset.get(run.dataset, "")),
                    "gpu": gpu_assignments.get(("ablation", run.dataset, table)),
                    "reuse_efficiency": False,
                }
            )

    comparison_shots = args.comparison_shots or list(SHOTS)
    for dataset in args.datasets:
        command_file = str(command_by_dataset.get(dataset, ""))
        for model in COMPARISON_LAUNCHERS:
            augments = (
                ("no_aug",)
                if model in ("NetMamba", "NetMambaPlus")
                else ("no_aug", "aug")
            )
            for shot in comparison_shots:
                for aug in augments:
                    for seed in args.seeds:
                        status, reason = "scheduled", ""
                        if args.gpu == "-1" and model in ("NetMamba", "NetMambaPlus"):
                            status = "disabled"
                            reason = "This baseline requires CUDA."
                        records.append(
                            {
                                "kind": "baseline",
                                "table": "main",
                                "row": f"{shot}-{aug}",
                                "column": dataset,
                                "dataset": dataset,
                                "model": model,
                                "k": shot,
                                "seq_len": args.seq_len,
                                "aug": aug,
                                "vp": "native",
                                "aux": "",
                                "u": 0,
                                "profile": False,
                                "seed": seed,
                                "status": status,
                                "reason": reason,
                                "run_dir": str(
                                    comparison_result_dir(
                                        args, model, dataset, shot, aug, seed
                                    )
                                ),
                                "command_file": command_file,
                                "gpu": gpu_assignments.get(("baseline", dataset, model)),
                                "reuse_efficiency": (
                                    model in ("ProtoNet", "MAML", "MetaRockETC")
                                    and shot == EFFICIENCY_SHOT
                                    and aug == "no_aug"
                                ),
                            }
                        )

            if model == "NetMambaPlus":
                for shot in comparison_shots:
                    for seed in args.seeds:
                        records.append(
                            {
                                "kind": "baseline",
                                "table": "main",
                                "row": f"{shot}-aug",
                                "column": dataset,
                                "dataset": dataset,
                                "model": model,
                                "k": shot,
                                "seq_len": args.seq_len,
                                "aug": "aug",
                                "vp": "native",
                                "aux": "",
                                "u": 0,
                                "profile": False,
                                "seed": seed,
                                "status": "not_applicable",
                                "reason": (
                                    "The native few-shot adapter has no Train-only "
                                    "augmentation stage; Validation/Test Support and Query stay clean."
                                ),
                                "run_dir": "",
                                "command_file": command_file,
                                "gpu": gpu_assignments.get(("baseline", dataset, model)),
                                "reuse_efficiency": False,
                            }
                        )

        # HyperTransformer appears in the manuscript's comparison table, but
        # this checkout contains no executable adapter. Record every missing
        # cell explicitly instead of silently omitting it or inventing a run.
        for shot in comparison_shots:
            for aug in ("no_aug", "aug"):
                records.append(
                    {
                        "kind": "baseline",
                        "table": "main",
                        "row": f"{shot}-{aug}",
                        "column": dataset,
                        "dataset": dataset,
                        "model": "HyperTransformer",
                        "k": shot,
                        "seq_len": args.seq_len,
                        "aug": aug,
                        "vp": "native",
                        "aux": "",
                        "u": 0,
                        "profile": False,
                        "seed": "",
                        "status": "blocked",
                        "reason": COMPARISON_UNAVAILABLE["HyperTransformer"],
                        "run_dir": "",
                        "command_file": command_file,
                        "gpu": None,
                        "reuse_efficiency": False,
                    }
                )

        if args.include_supervised:
            for method in SUPERVISED_METHODS:
                gpu = gpu_assignments.get(("supervised", dataset, method))
                status = "disabled" if gpu is None else "scheduled"
                records.append(
                    {
                        "kind": "supervised_baseline",
                        "table": "supervised",
                        "row": method,
                        "column": dataset,
                        "dataset": dataset,
                        "model": method,
                        "k": None,
                        "seq_len": args.seq_len,
                        "aug": "none",
                        "vp": "none",
                        "aux": "",
                        "u": 0,
                        "profile": False,
                        "seed": " ".join(map(str, args.seeds)),
                        "status": status,
                        "reason": "This supervised baseline requires CUDA." if status == "disabled" else "",
                        "run_dir": str(args.result_root / "supervised" / dataset / method),
                        "command_file": command_file,
                        "gpu": gpu,
                        "reuse_efficiency": False,
                    }
                )

    records.sort(
        key=lambda item: (
            item["kind"],
            item["dataset"],
            item["table"],
            item["model"],
            str(item["row"]),
            str(item["seed"]),
        )
    )
    stem = path.name.removesuffix(".commands.txt")
    json_path = path.with_name(f"{stem}.experiment_matrix.json")
    csv_path = path.with_name(f"{stem}.experiment_matrix.csv")
    metadata = {
        "protocol": {
            "pcap_backend": "darkflow",
            "pcap_fallback_backend": "scapy",
            "pcap_flow_mode": args.pcap_flow_mode,
            "pcap_idle_timeout": args.idle_timeout,
            "drop_seq_len": args.drop_seq_len,
            "include_udp": args.include_udp,
            "adaptive_kq": args.adaptive_query,
            "hypertor_python": args.python,
            "netmamba_python": pyenv_python("netmamba"),
            "netmambaplus_python": pyenv_python("netmambaplus"),
            "gpu_pool": gpu_pool(args),
            "gpu_allocation": "round_robin_across_all_dataset_table_and_baseline_commands",
            "include_supervised": args.include_supervised,
            "comparison_pcap_policies": {
                model: {
                    "pcap_backend": "scapy" if model == "NetMamba" else "darkflow",
                    "pcap_flow_mode": comparison_flow_mode(args, model),
                }
                for model in COMPARISON_LAUNCHERS
            },
            "train_fraction": args.train_fraction,
            "validation_fraction_of_outer_train": args.val_fraction,
            "effective_split": [
                round(args.train_fraction * (1 - args.val_fraction), 4),
                round(args.train_fraction * args.val_fraction, 4),
                round(1 - args.train_fraction, 4),
            ],
            "comparison_shots": comparison_shots,
            "training_seeds": args.seeds,
            "evaluation_episodes_per_seed": args.eval_episodes,
            "augmented_tcp_flows_per_class": args.simulation_samples,
            "zero_aug_budget_means_all_tcp_flows": args.simulation_samples == 0,
            "augmentation_policy": {
                "scope": "outer_training_partition_only",
                "protocols": ["TCP"],
                "views_per_selected_source_flow": 1,
                "source_flow_rows_are_duplicated": False,
                "clean_vs_augmented_sampling_probability": 0.5,
                "validation_and_test_augmented": False,
                "budget": (
                    "all_eligible_training_tcp_flows"
                    if args.simulation_samples == 0
                    else args.simulation_samples
                ),
            },
            "comparison_aug_variants": args.comparison_aug_variants,
            "selected_augmentation": args.full_aug,
        },
        "counts": {
            "records": len(records),
            "scheduled_records": sum(
                r["status"] == "scheduled" for r in records
            ),
            "blocked_records": sum(r["status"] == "blocked" for r in records),
            "disabled_records": sum(
                r["status"] == "disabled" for r in records
            ),
            "unique_hypertor_runs": len(jobs),
            "unique_baseline_runs": len(
                {
                    (r["model"], r["dataset"], r["k"], r["aug"], r["seed"])
                    for r in records
                    if r["kind"] == "baseline" and r["status"] == "scheduled"
                }
            ),
        },
        "records": records,
    }
    json_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    fields = [
        "kind",
        "table",
        "row",
        "column",
        "dataset",
        "model",
        "k",
        "seq_len",
        "aug",
        "vp",
        "aux",
        "u",
        "profile",
        "seed",
        "status",
        "reason",
        "run_dir",
        "command_file",
        "gpu",
        "reuse_efficiency",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return json_path, csv_path, metadata["counts"]


def write_run_commands(out, train, evaluate, env):
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd -- {shlex.quote(str(ROOT))}",
    ]
    for name in (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CONDA_PREFIX",
        "VIRTUAL_ENV",
        "PYTHONUNBUFFERED",
        "CUDA_VISIBLE_DEVICES",
        "PYTHONPATH",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "CUBLAS_WORKSPACE_CONFIG",
    ):
        if name in env:
            lines.append(f"export {name}={shlex.quote(str(env[name]))}")
    lines.extend(
        [
            "",
            "# Training command",
            shlex.join(train),
            "",
            "# Evaluation command",
            shlex.join(evaluate),
            "",
        ]
    )
    path = out / "commands.sh"
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)
    return path


def run_phase(phase, command, out, env):
    phase_path = out / f"{phase}.log"
    combined_path = out / "run.log"
    command_line = shlex.join(command)
    start = datetime.now().astimezone().isoformat(timespec="seconds")
    started = time.monotonic()
    header = (
        f"\n[{start}] {phase.upper()} START\nCOMMAND: {command_line}\nCWD: {ROOT}\n"
    )

    with (
        phase_path.open("w", encoding="utf-8") as phase_log,
        combined_path.open("a", encoding="utf-8") as combined_log,
    ):
        phase_log.write(header)
        phase_log.flush()
        combined_log.write(header)
        combined_log.flush()
        print(header, end="", flush=True)
        try:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                phase_log.write(line)
                phase_log.flush()
                combined_log.write(line)
                combined_log.flush()
                sys.stdout.write(line)
            return_code = process.wait()
        except BaseException as exc:
            failure = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {phase.upper()} ERROR: {exc!r}\n"
            phase_log.write(failure)
            combined_log.write(failure)
            phase_log.flush()
            combined_log.flush()
            print(failure, end="", flush=True)
            raise

        elapsed = time.monotonic() - started
        footer = (
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
            f"{phase.upper()} FINISH exit_code={return_code} elapsed_seconds={elapsed:.3f}\n"
        )
        phase_log.write(footer)
        combined_log.write(footer)
        phase_log.flush()
        combined_log.flush()
        print(footer, end="", flush=True)

    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


@dataclasses.dataclass(frozen=True)
class Run:
    dataset: str
    k: int
    t: int
    aug: str = "NoAug"
    vp: str = "off"  # off, fixed1 ... fixed5, variable
    aux: str = ""
    u: int = 0
    profile: bool = False
    seed: int = 2026


def plan(args):
    """Map every table cell to its runs, reusing identical configurations."""
    cells = {}

    def add(table, row, col, dataset, k, t, **kw):
        if table in args.tables and dataset in args.datasets:
            cells[table, row, col] = tuple(
                Run(dataset, k, t, seed=s, **kw) for s in args.seeds
            )

    for d in DATASETS:
        for aug in AUGS:
            add("tcpaug", aug, d, d, args.k, args.seq_len, aug=aug)
        for vp in (*[f"fixed{i}" for i in range(1, 6)], "variable"):
            add("vp", vp, d, d, args.k, args.seq_len, aug=args.full_aug, vp=vp)

    # Main Table: the proposed model is evaluated at every requested shot on
    # all four datasets, with and without the selected sequence augmentation.
    for d in DATASETS:
        for k in SHOTS:
            for aug in ("NoAug", args.full_aug):
                add(
                    "main",
                    f"{k}-{aug}",
                    d,
                    d,
                    k,
                    args.seq_len,
                    aug=aug,
                    vp="variable",
                )

    # VP training-curve panels: the first three datasets use the clean
    # single-flow setting; SC additionally isolates SimNagle and SimNagle+U=3.
    for d in DATASETS[:3]:
        for vp in ("off", "variable"):
            add(
                "vp_context",
                f"NoAug:{vp}",
                d,
                d,
                args.k,
                args.seq_len,
                aug="NoAug",
                vp=vp,
            )
    for context, aug, u in (
        ("NoAug", "NoAug", 0),
        ("SimNagle", "SimNagle", 0),
        (f"SimNagle+U{args.full_u}", "SimNagle", args.full_u),
    ):
        for vp in ("off", "variable"):
            add(
                "vp_context",
                f"{context}:{vp}",
                "sc",
                "sc",
                args.k,
                args.seq_len,
                aug=aug,
                vp=vp,
                aux=AUX[2] if u else "",
                u=u,
            )

    # Accuracy-vs-sequence-length follows the manuscript's SafeSurf2025
    # experiment. The separate computational-cost sweep remains on SC below.
    for t in LENGTHS:
        add(
            "seqlen",
            str(t),
            "safesurf2025",
            "safesurf2025",
            args.k,
            t,
            aug=args.full_aug,
            vp="variable",
        )

    for a, v, g in COMPONENTS:
        for k in SHOTS:
            add(
                "component",
                f"{a}{v}{g}",
                str(k),
                "sc",
                k,
                args.seq_len,
                aug=args.full_aug if a else "NoAug",
                vp="variable" if v else "off",
                aux=AUX[2] if g else "",
                u=args.full_u if g else 0,
            )
    for t in LENGTHS:
        add(
            "cost",
            str(t),
            "cost",
            "sc",
            args.k,
            t,
            aug=args.full_aug,
            vp="variable",
            aux=AUX[2],
            u=args.full_u,
            profile=True,
        )
    add(
        "auxiliary",
        "Labeled-only",
        "baseline",
        "sc",
        args.k,
        args.seq_len,
        aug="NoAug",
        vp="off",
    )
    for aux in AUX:
        for u in US:
            add(
                "auxiliary",
                aux,
                str(u),
                "sc",
                args.k,
                args.seq_len,
                aug="NoAug",
                vp="off",
                aux=aux,
                u=u,
            )

    # The efficiency table compares the same 10-shot, T=32 target model with
    # auxiliary context disabled/enabled. Baseline 10-shot NoAug jobs are
    # reused from the main comparison launchers.
    for row, aux, u in (
        ("Supervised", "", 0),
        ("FGUC", AUX[2], args.full_u),
    ):
        add(
            "efficiency",
            row,
            "sc",
            "sc",
            EFFICIENCY_SHOT,
            args.seq_len,
            aug=args.full_aug,
            vp="variable",
            aux=aux,
            u=u,
            profile=True,
        )
    return cells


def read_config(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Path config must be a JSON object")
    return data


def parse_label_spec(spec):
    """Parse a comma-separated global class-ID specification."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"Invalid empty class selection: {spec!r}")

    labels = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"Invalid class selection: {spec!r}")
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2:
                raise ValueError(f"Invalid class range: {token!r}")
            lo, hi = map(int, parts)
            if lo > hi:
                raise ValueError(f"Invalid descending class range: {token!r}")
            labels.extend(range(lo, hi + 1))
        else:
            labels.append(int(token))

    if (
        not labels
        or len(labels) != len(set(labels))
        or any(x not in range(8) for x in labels)
    ):
        raise ValueError(f"Expected unique global class IDs in 0..7, got {labels}")

    return sorted(labels)


def validate_dataset_labels(dataset, labels, context="selected"):
    allowed = set(DATASET_CLASS_IDS[dataset])
    invalid = sorted(set(labels) - allowed)
    if invalid:
        if dataset in ("safesurf2025", "sc") and 4 in invalid:
            raise ValueError(
                f"{dataset} has no P2P class (global ID 4); {context} labels "
                "must be selected from 0,1,2,3,5,6,7"
            )
        raise ValueError(f"Unsupported {context} class IDs for {dataset}: {invalid}")
    if len(labels) < 2:
        raise ValueError(f"{dataset} requires at least two selected classes")


def path_for(args, config, run):
    cfg = config.get(run.dataset, {})
    raw = args.data_root / "_traces" / "_raw"
    pcap = Path(cfg.get("pcap", raw / DATA_PATHS[run.dataset])).expanduser().resolve()
    labels = str(cfg.get("labels", LABELS[run.dataset]))
    validate_dataset_labels(
        run.dataset, parse_label_spec(labels), context="paths-config"
    )
    label_map = cfg.get("label_map", str(ROOT / "label_map.json"))
    aux_train = aux_test = ""
    if run.aux:
        auxcfg = cfg.get("auxiliary", {}).get(run.aux, {})
        if isinstance(auxcfg, str):
            auxcfg = {"train": auxcfg, "test": auxcfg}
        default = str(raw / "SC" / run.aux)
        aux_train = str(Path(auxcfg.get("train", default)).expanduser().resolve())
        aux_test = str(Path(auxcfg.get("test", aux_train)).expanduser().resolve())
    return (
        pcap,
        labels,
        str(Path(label_map).expanduser().resolve()) if label_map else "",
        aux_train,
        aux_test,
    )


def boolean(name, value):
    return f"--{name}={'true' if value else 'false'}"


def base_flags(args, config, run):
    pcap, labels, label_map, aux_train, _aux_test = path_for(args, config, run)
    if not run.u:
        aux_train = ""
    label_ids = parse_label_spec(labels)
    n = args.n_way if args.n_way is not None else len(label_ids)
    if not 2 <= n <= len(label_ids):
        raise ValueError(
            f"{run.dataset} has {len(label_ids)} selected classes "
            f"{label_ids}; cannot run {n}-way episodes"
        )
    # SimAll follows hypertor/aug/fp_multi_flows.py: Nagle + shift + loss;
    # separate duplication is deliberately off (already simulated in Nagle).
    out = [
        f"--train_dataset={run.dataset}:{labels}",
        f"--test_dataset={run.dataset}:{labels}",
        f"--eval_datasets={run.dataset}",
        "--test_split=test",
        f"--data_pcap_dir={pcap}",
        f"--data_numpy_dir={args.cache_root / run.dataset / 'cache'}",
        f"--pcap_label_map={label_map}",
        f"--num_labels={n}",
        f"--samples_transformer={n * (run.k + run.u)}",
        f"--samples_cnn={n * args.q}",
        f"--eval_batch_size={n * args.q}",
        f"--flows_shape={args.height},{run.t}",
        f"--shared_input_dim={args.height}",
        f"--tcpsim_target_seq_len={run.t}",
        f"--drop_seq_len={args.drop_seq_len}",
        f"--samples_per_label={args.samples_per_label}",
        "--newold_flows=1",
        "--num_flows=1",
        "--pcap_backend=darkflow",
        "--pcap_fallback_backend=scapy",
        f"--pcap_flow_mode={args.pcap_flow_mode}",
        f"--pcap_idle_timeout={args.idle_timeout}",
        "--pcap_packet_limit=256",
        "--pcap_deduplicate=true",
        "--pcap_strict_labels=true",
        boolean("pcap_recursive", args.recursive),
        boolean("include_udp", args.include_udp),
        f"--pcap_sampling_seed={args.sampling_seed}",
        f"--pcap_train_fraction={args.train_fraction}",
        f"--pcap_val_fraction={args.val_fraction}",
        boolean("pcap_adaptive_query", args.adaptive_query),
        f"--pcap_val_every={args.val_every}",
        f"--pcap_val_episodes={args.val_episodes}",
        boolean("support_conditioned_bn", args.support_conditioned_bn),
        f"--pcap_split_seed={args.split_seed}",
        "--shuffle_labels_seed=0",
        f"--experiment_seed={run.seed}",
        f"--eval_seed={args.eval_seed}",
        f"--train_steps={args.train_steps}",
        f"--steps_between_saves={args.save_every}",
        f"--learning_rate={args.lr}",
        f"--push_start={args.push_start}",
        f"--push_freq={args.push_freq}",
        f"--push_warmup_steps={args.push_warmup}",
        f"--push_last_steps={args.push_last_steps}",
        "--warmup_steps=0",
        "--num_layerwise_features=8",
        "--default_num_channels=8",
        "--kernel_size=3",
        "--stride=1",
        "--lw_key_query_dim=1.0",
        "--lw_value_dim=1.0",
        "--lw_inner_dim=1.0",
        "--cnn_model_name=maxpool-4-layer",
        "--embedding_dim=32",
        "--num_layers=3",
        "--heads=2",
        "--shared_feature_extractor=3-layer-bn",
        "--shared_features_dim=32",
        "--shared_feature_extractor_padding=same",
        "--layerwise_generator=joint",
        "--lw_weight_allocation=output",
        "--lw_use_nonlinear_feature=false",
        "--lw_generate_bias=false",
        "--lw_generate_bn=false",
        "--use_decoder=false",
        "--add_trainable_weights=false",
        "--balanced_batches=true",
        "--per_label_augmentation=false",
        "--test_per_label_augmentation=false",
        "--smooth_probability=0",
        "--negate_probability=0",
        "--test_smooth_probability=0",
        "--test_negate_probability=0",
        "--number_of_trained_cnn_layers=0",
        "--use_darkflow=true",
        "--shared_head_weight=0",
        boolean("simulate_nagle", run.aug in ("SimAll", "SimNagle")),
        boolean("simulate_packet_shift", run.aug in ("SimAll", "SimShift")),
        boolean("simulate_packet_loss", run.aug in ("SimAll", "SimLoss")),
        "--simulate_packet_duplication=false",
        f"--simulation_seeds={args.simulation_seeds}",
        f"--simulation_samples_perclass={args.simulation_samples}",
        f"--simulation_views_per_flow={args.comparison_aug_variants}",
        boolean("use_variable_proto", run.vp != "off"),
        boolean("adaptive_proto_allocation", run.vp == "variable"),
        f"--prototypes={int(run.vp[5:]) if run.vp.startswith('fixed') else 1}",
        "--prototype_size=1,1",
        boolean("use_unlabeled", bool(run.u)),
        f"--unlabeled_samples_per_class={run.u}",
        f"--data_unlabeled_pcap_dir={aux_train}",
        f"--num_task_evals={args.eval_episodes}",
        "--num_eval_batches=1",
        f"--profile_episodes={args.profile_episodes}",
        f"--profile_warmup={args.profile_warmup}",
        "--use_ddp=false",
        f"--gpus={args.gpu}",
        boolean("require_cuda", args.gpu != "-1"),
    ]
    if run.u > 0:
        out.append(f"--max_prob_remove_unlabeled={MAX_PROB_REMOVE_UNLABELED:g}")

    return out


def code_hash():
    h = hashlib.sha256()
    for p in sorted((ROOT / "hypertor").rglob("*.py")) + [Path(__file__)]:
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def job(args, cfg, run, version):
    flags = base_flags(args, cfg, run)
    manifest = {"run": dataclasses.asdict(run), "flags": flags, "code_sha256": version}
    # Prevent two incompatible configurations from sharing checkpoints.
    tag = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    out = (
        args.result_root
        / "runs"
        / run.dataset
        / f"{run.k}shot_T{run.t}_{run.aug}_{run.vp}_U{run.u}_{tag}"
    )
    flags += [f"--train_log_dir={out}"]
    python = args.python or sys.executable
    train = [python, "-m", "hypertor.train", *flags]
    evaluate = [
        python,
        "-m",
        "hypertor.evaluate",
        *flags,
        "--eval_once=true",
        boolean("profile_cost", run.profile),
    ]
    return out, manifest, train, evaluate


def read_result(out, manifest):
    try:
        if json.loads((out / "manifest.json").read_text()) != manifest:
            return None

        result = json.loads((out / "eval/results.json").read_text())
        cost = json.loads((out / "training_cost.json").read_text())
        test = result["datasets"]["test"]
        if not 0 <= test["accuracy"] <= 1:
            return None
        if manifest["run"]["profile"] and not test.get("cost"):
            return None

        plan = result.get("episode_plan")
        query_fields = (
            {
                "requested_q_query": plan["requested_q_query"],
                "effective_q_query": plan["effective_q_query"],
            }
            if plan
            else {}
        )

        return {
            "accuracy": test["accuracy"],
            **query_fields,
            **cost,
            **{k: v for k, v in test.get("cost", {}).items() if k != "accuracy"},
        }
    except (OSError, KeyError, ValueError, TypeError):
        return None


def execute(args, cfg, run, spec):
    # Tables can share an identical Run. Serialize that run across launchers,
    # then recheck its result after acquiring the lock instead of retraining it.
    import fcntl

    out = spec[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_name(f".{out.name}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        _execute_locked(args, cfg, run, spec)


def _execute_locked(args, cfg, run, spec):
    out, manifest, train, evaluate = spec
    if read_result(out, manifest) is not None:
        print(f"[DONE] {out}", flush=True)
        return
    pcap, _, label_map, aux_train, aux_test = path_for(args, cfg, run)
    for directory in (str(pcap), aux_train, aux_test):
        if directory and not Path(directory).is_dir():
            raise FileNotFoundError(
                f"Missing PCAP directory: {directory}; use --paths-config"
            )
    if label_map and not Path(label_map).is_file():
        raise FileNotFoundError(label_map)
    # No silent partial-run resume: old checkpoints may use another data pool
    # and a resumed training cost would omit prior wall-clock time.
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Incomplete run at {out}. Move it aside before rerunning.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        CUDA_VISIBLE_DEVICES=args.gpu if args.gpu != "-1" else "",
    )
    commands_path = write_run_commands(out, train, evaluate, env)
    metadata = {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cwd": str(ROOT),
        "host": socket.gethostname(),
        "python": train[0],
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", ""),
        "environment": {
            name: env[name]
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "PYTHONPATH",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG",
            )
            if name in env
        },
        "commands_file": str(commands_path),
    }
    (out / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[RUN] {out}", flush=True)
    run_phase("train", train, out, env)
    run_phase("evaluate", evaluate, out, env)
    if read_result(out, manifest) is None:
        raise RuntimeError(f"Missing/invalid result: {out}")
    with (out / "run.log").open("a", encoding="utf-8") as log:
        log.write(
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] RUN COMPLETE\n"
        )


def collect(args, cells, jobs):
    report_root = args.report_root or args.result_root
    report_root.mkdir(parents=True, exist_ok=True)
    rows, values = [], {}
    for key, runs in cells.items():
        results = []
        for run in runs:
            out, manifest, *_ = jobs[run]
            result = read_result(out, manifest)
            rows.append(
                {
                    "kind": "hypertor",
                    "table": key[0],
                    "row": key[1],
                    "column": key[2],
                    **dataclasses.asdict(run),
                    "status": "complete" if result is not None else "missing",
                    "run_dir": str(out),
                    **(result or {}),
                }
            )
            results.append(result)
        if results and all(r is not None for r in results):
            keys = set.intersection(*(set(r) for r in results))
            values[key] = {
                k: sum(r[k] for r in results) / len(results)
                for k in keys
                if all(
                    isinstance(r[k], (float, int)) and math.isfinite(r[k])
                    for r in results
                )
            }

    comparison_values, comparison_rows = collect_comparison_results(args)
    rows.extend(comparison_rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (report_root / "results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def val(table, row, col, key="accuracy", pct=True):
        x = values.get((table, row, col), {}).get(key)
        if x is None:
            return "--"
        return f"{100 * x:.2f}\\%" if pct else f"{x:.4f}"

    def baseline_val(method, dataset, shot, aug):
        model = "NetMambaPlus" if method == "NetMamba+" else method
        if method == "HyperTransformer":
            return "--"
        if method in ("NetMamba", "NetMamba+", "NetMambaPlus") and aug == "aug":
            return "N/A"
        x = comparison_values.get((model, dataset, shot, aug), {}).get(
            "accuracy_pct"
        )
        return "--" if x is None else f"{x:.2f}\\%"

    def tex_table(header, lines, align):
        return (
            "\n".join(
                [
                    r"\begin{tabular}{" + align + "}",
                    r"\toprule",
                    header + " \\\\",
                    r"\midrule",
                    *lines,
                    r"\bottomrule",
                    r"\end{tabular}",
                ]
            )
            + "\n"
        )

    def line(items):
        return " & ".join(items) + " \\\\"

    tex = {}
    header = "Configuration & " + " & ".join(DISPLAY)
    main_methods = (
        ("ML", "ProtoNet"),
        ("ML", "MAML"),
        ("ML", "HyperTransformer"),
        ("ML", "MetaRockETC"),
        ("FT", "LEXNet"),
        ("FT", "NetMamba"),
        ("FT", "NetMamba+"),
        ("ML", "Ours"),
    )
    main_lines = []
    for k in SHOTS:
        for paradigm, method in main_methods:
            metrics = []
            for d in DATASETS:
                if method == "Ours":
                    metrics.extend(
                        [
                            val("main", f"{k}-NoAug", d),
                            val("main", f"{k}-{args.full_aug}", d),
                        ]
                    )
                else:
                    metrics.extend(
                        [
                            baseline_val(method, d, k, "no_aug"),
                            baseline_val(method, d, k, "aug"),
                        ]
                    )
            main_lines.append(line([str(k), paradigm, method, *metrics]))
    tex["main"] = tex_table(
        "Shot & Paradigm & Method & "
        + " & ".join(
            f"{dataset} {aug}"
            for dataset in DISPLAY
            for aug in ("w/o Aug.", "w/ Aug.")
        ),
        main_lines,
        "cclcccccccc",
    )
    tex["tcpaug"] = tex_table(
        header,
        [
            line(
                [r"Baseline (NoAug)" if a == "NoAug" else a]
                + [val("tcpaug", a, d) for d in DATASETS]
            )
            for a in AUGS
        ],
        "lcccc",
    )
    vps = (*[f"fixed{i}" for i in range(1, 6)], "variable")
    vp_names = [
        r"Single ($P=1$)",
        *[f"Fixed-{i} ($P={i}$)" for i in range(2, 6)],
        r"Variable-$P$ (Ours)",
    ]
    tex["vp"] = tex_table(
        header,
        [
            line([name] + [val("vp", v, d) for d in DATASETS])
            for v, name in zip(vps, vp_names)
        ],
        "lcccc",
    )
    vp_context_rows = [(d, "NoAug") for d in DATASETS[:3]] + [
        ("sc", "NoAug"),
        ("sc", "SimNagle"),
        ("sc", f"SimNagle+U{args.full_u}"),
    ]
    tex["vp_context"] = tex_table(
        "Dataset & Context & VP off & Variable-$P$",
        [
            line(
                [
                    DISPLAY[DATASETS.index(d)],
                    context,
                    val("vp_context", f"{context}:off", d),
                    val("vp_context", f"{context}:variable", d),
                ]
            )
            for d, context in vp_context_rows
        ],
        "llcc",
    )
    tex["seqlen"] = tex_table(
        "Sequence length $T$ & SafeSurf2025 accuracy",
        [
            line([str(t), val("seqlen", str(t), "safesurf2025")])
            for t in LENGTHS
        ],
        "lc",
    )
    tex["component"] = tex_table(
        "TCP-Aug & VP & FGUC & 5-shot & 10-shot & 20-shot",
        [
            line(
                [r"$\checkmark$" if flag else "--" for flag in flags]
                + [val("component", "".join(map(str, flags)), str(k)) for k in SHOTS]
            )
            for flags in COMPONENTS
        ],
        "cccccc",
    )
    cost_keys = (
        "generator_params_M",
        "cnn_params_M",
        "cnn_macs_M_per_flow",
        "training_gpu_hours",
        "peak_eval_gpu_memory_GB",
        "weight_gen_ms",
        "cnn_infer_ms",
    )
    tex["cost"] = tex_table(
        "Configuration & Generator (M) & CNN (M) & MACs (M/flow) & GPU-h & Peak GB & Gen. ms & Infer. ms",
        [
            line(
                [f"$T={t}$"]
                + [
                    val("cost", str(t), "cost", key, False)
                    for key in cost_keys
                ]
            )
            for t in LENGTHS
        ],
        "lccccccc",
    )

    baseline_efficiency_keys = {
        "generator_params_M": "meta_model_params_m",
        "cnn_params_M": "target_params_m",
        "training_gpu_hours": "gpu_hours",
        "weight_gen_ms": "adaptation_ms",
        "cnn_infer_ms": "query_ms_per_episode",
        "peak_eval_gpu_memory_GB": "eval_peak_memory_gb",
    }

    def efficiency_value(model, row, key):
        if row in ("Supervised", "FGUC"):
            ours_key = {
                "generator_params_M": "generator_params_M",
                "cnn_params_M": "cnn_params_M",
                "training_gpu_hours": "training_gpu_hours",
                "weight_gen_ms": "weight_gen_ms",
                "cnn_infer_ms": "cnn_infer_ms",
                "peak_eval_gpu_memory_GB": "peak_eval_gpu_memory_GB",
            }[key]
            return val("efficiency", row, "sc", ours_key, False)
        if model == "HyperTransformer":
            return "--"
        result = comparison_values.get(
            (model, "sc", EFFICIENCY_SHOT, "no_aug"), {}
        )
        metric = baseline_efficiency_keys[key]
        value = result.get(metric)
        return "--" if value is None else f"{value:.4f}"

    efficiency_rows = []
    for label, model, row in (
        ("ProtoNet", "ProtoNet", ""),
        ("MAML", "MAML", ""),
        ("HyperTransformer", "HyperTransformer", ""),
        ("MetaRockETC", "MetaRockETC", ""),
        ("Ours (Supervised)", "Ours", "Supervised"),
        ("Ours (FGUC)", "Ours", "FGUC"),
    ):
        efficiency_rows.append(
            line(
                [label]
                + [
                    efficiency_value(model, row, key)
                    for key in baseline_efficiency_keys
                ]
            )
        )
    tex["efficiency"] = tex_table(
        "Method & Meta-model Params (M) & Target Params (M) & GPU-h & Adaptation (ms) & Query (ms/episode) & Peak Memory (GB)",
        efficiency_rows,
        "lcccccc",
    )
    names = ("Random selection", "Shuffled fingerprint-guided", "Fingerprint-guided")
    # A labeled-only baseline has no U dimension; display its actual result in one merged cell.
    baseline = val("auxiliary", "Labeled-only", "baseline")
    tex["auxiliary"] = tex_table(
        "Selection Strategy & " + " & ".join(f"$U_{u}$" for u in US),
        [line(["Labeled-only", r"\multicolumn{6}{c}{" + baseline + "}"])]
        + [
            line([name] + [val("auxiliary", aux, str(u)) for u in US])
            for aux, name in zip(AUX, names)
        ],
        "lcccccc",
    )
    for name in args.tables:
        (report_root / f"{name}.tex").write_text(tex[name], encoding="utf-8")
    baseline_complete = sum(row["status"] == "complete" for row in comparison_rows)
    print(
        f"[COLLECT] {len(values)}/{len(cells)} HyperTor table cells complete; "
        f"{baseline_complete}/{len(comparison_rows)} baseline runs collected: "
        f"{report_root}",
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", nargs="+", choices=TABLES, default=list(TABLES))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--cache-root", type=Path, default=ROOT / "data")
    p.add_argument("--result-root", type=Path, default=ROOT / "results/ablation")
    p.add_argument(
        "--report-root",
        type=Path,
        help="Optional separate CSV/TeX output directory; checkpoints stay in --result-root.",
    )
    p.add_argument(
        "--log-root",
        type=Path,
        help="Directory for the timestamped launcher log and concise command plan",
    )
    p.add_argument("--paths-config", type=Path)
    p.add_argument(
        "--python",
        default=None,
        help=(
            "HyperTor/Poetry interpreter. Defaults to `poetry env info --executable` "
            "for this checkout, then the current interpreter if Poetry is unavailable."
        ),
    )
    p.add_argument("--gpu", default="0", help="One CUDA device; -1 for CPU smoke runs")
    p.add_argument(
        "--gpu-lock-file",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--gpus",
        nargs="+",
        default=None,
        help=(
            "Physical GPU IDs for dry-run command generation, allocated round-robin "
            "across all dataset/table/baseline processes (e.g. --gpus 0 1). "
            "Overrides the single --gpu value in generated scripts."
        ),
    )
    p.add_argument(
        "--include-supervised",
        action="store_true",
        help=(
            "Also generate one supervised LEXNet, NetMamba and NetMambaPlus "
            "command per dataset with their method-specific Python environments."
        ),
    )
    p.add_argument(
        "--n-way",
        type=int,
        default=None,
        help="Episode way; default uses every selected class for each dataset",
    )
    p.add_argument(
        "--k", type=int, default=5, help="K for TCP-Aug, VP, cost and auxiliary tables"
    )
    p.add_argument("--q", type=int, default=15, help="query flows per class")
    p.add_argument(
        "--comparison-shots",
        type=int,
        nargs="+",
        choices=SHOTS,
        default=list(SHOTS),
        help="Shots for baseline comparison commands (default: 5 10 20)",
    )
    p.add_argument(
        "--adaptive-query",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Adapt K/Q independently per class to disjoint Fit/Validation/Test "
            "capacities (default); use --no-adaptive-query for fixed K/Q."
        ),
    )
    p.add_argument(
        "--height",
        type=int,
        default=3,
        help="HyperTor feature height (fixed at 3: direction, length, elapsed time).",
    )
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--full-aug", choices=AUGS[1:], default="SimAll")
    p.add_argument("--full-u", type=int, choices=US, default=3)
    p.add_argument("--train-steps", type=int, default=60000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--push-start", type=int, default=7500)
    p.add_argument("--push-freq", type=int, default=1000)
    p.add_argument("--push-warmup", type=int, default=3000)
    p.add_argument("--push-last-steps", type=int, default=2000)
    p.add_argument("--eval-episodes", type=int, default=1000)
    p.add_argument("--profile-episodes", type=int, default=100)
    p.add_argument("--profile-warmup", type=int, default=20)
    p.add_argument(
        "--samples-per-label",
        type=int,
        default=0,
        help="Maximum eligible original flows per class; 0 uses every eligible flow.",
    )
    p.add_argument("--drop-seq-len", type=int, default=5)
    p.add_argument("--simulation-seeds", default="2026,2026")
    p.add_argument(
        "--simulation-samples",
        type=int,
        default=0,
        help="Augmented TCP source Flows per class; 0 augments every eligible training TCP Flow.",
    )
    p.add_argument(
        "--comparison-aug-variants",
        type=int,
        default=2,
        help=(
            "Augmented sequence views per original TCP Flow for HyperTor and "
            "all compatible packet-sequence baselines (1..4)."
        ),
    )
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction of outer Train reserved for clean validation; 0.1 gives 72:8:20 with train-fraction=0.8.",
    )
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-episodes", type=int, default=64)
    p.add_argument(
        "--support-conditioned-bn", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--sampling-seed", type=int, default=2026)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(2026, 2031)))
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-udp", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--pcap-flow-mode",
        choices=("darkflow", "cicflowmeter", "legacy"),
        default="darkflow",
        help="Flow partitioning for HyperTor and comparison jobs (default: native DarkFlow).",
    )
    p.add_argument("--idle-timeout", type=float, default=240.0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--collect-only", action="store_true")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.gpu != "-1" and not args.gpu.isdigit():
        p.error("Use a single GPU index or -1")
    if args.gpu == "-1" and args.gpus:
        p.error("Use --gpu -1 for CPU runs; do not combine it with --gpus")
    if args.gpu == "-1" and args.gpu_lock_file is not None:
        p.error("--gpu-lock-file is only valid for CUDA runs")
    if args.gpus and not (args.dry_run or args.collect_only):
        p.error("--gpus is for --dry-run command allocation; direct runs use --gpu")
    if args.include_supervised and not args.dry_run:
        p.error("--include-supervised is a dry-run command-generation option")
    try:
        gpu_pool(args)
    except ValueError as exc:
        p.error(str(exc))
    if not args.adaptive_query:
        p.error(
            "These experiments require adaptive K/Q. Do not use --no-adaptive-query."
        )
    if args.height != 3:
        p.error(
            "HyperTor input height is fixed at 3: "
            "pkt_dir_seq, pkt_len_seq, pkt_usec_seq"
        )
    if (
        min(
            args.k,
            args.q,
            args.train_steps,
            args.push_freq,
            args.eval_episodes,
            args.profile_episodes,
            args.save_every,
        )
        <= 0
        or min(args.val_every, args.val_episodes) < 1
        or not 0 < args.train_fraction < 1
        or not 0 <= args.val_fraction < 1
        or not 2 <= args.seq_len <= 256
        or not 2 <= args.drop_seq_len <= 256
        or (args.n_way is not None and args.n_way < 2)
        or args.samples_per_label < 0
        or args.simulation_samples < 0
        or not 1 <= args.comparison_aug_variants <= 4
        or not args.comparison_shots
        or len(set(args.comparison_shots)) != len(args.comparison_shots)
    ):
        p.error("Invalid experiment sizes or train fraction")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Seeds must be unique and nonnegative")
    for name in ("data_root", "cache_root", "result_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    args.python = resolve_hypertor_python(args.python)

    if args.report_root is not None:
        args.report_root = args.report_root.expanduser().resolve()
    args.log_root = (
        args.log_root.expanduser().resolve()
        if args.log_root
        else (args.result_root / "_logs").resolve()
    )
    log_context = start_batch_logging(args)
    try:
        cfg = read_config(args.paths_config)
        cells = plan(args)
        version = code_hash()
        jobs = {r: job(args, cfg, r, version) for rs in cells.values() for r in rs}
        if not cells:
            p.error("No experiments match --tables/--datasets")

        print(f"{len(cells)} table cells / {len(jobs)} unique runs", flush=True)
        print(f"[LOG] command plan/log: {log_context[3]}", flush=True)
        if args.dry_run:
            command_files = save_dry_run_commands(
                log_context[3], args, cfg, jobs, sys.argv[1:]
            )
            matrix_json, matrix_csv, matrix_counts = save_experiment_matrix(
                log_context[3], args, cells, jobs, command_files
            )
            print(f"[DRY-RUN] command manifest: {log_context[3]}", flush=True)
            print(
                "[DRY-RUN] experiment matrix: "
                f"{matrix_json} / {matrix_csv} "
                f"(unique HyperTor={matrix_counts['unique_hypertor_runs']}, "
                f"unique baselines={matrix_counts['unique_baseline_runs']}, "
                f"blocked={matrix_counts['blocked_records']}, "
                f"disabled={matrix_counts['disabled_records']})",
                flush=True,
            )
            for command_file in command_files:
                print(f"[DRY-RUN] dataset commands: {command_file}", flush=True)
            return

        gpu_lock_handle = None
        try:
            if args.gpu_lock_file is not None and not args.collect_only:
                lock_path = args.gpu_lock_file.expanduser()
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                gpu_lock_handle = lock_path.open("a")
                print(f"[GPU QUEUE] waiting for {lock_path}", flush=True)
                fcntl.flock(gpu_lock_handle.fileno(), fcntl.LOCK_EX)
                print(f"[GPU QUEUE] acquired {lock_path}", flush=True)
            if not args.collect_only:
                for run, spec in jobs.items():
                    execute(args, cfg, run, spec)
        finally:
            if gpu_lock_handle is not None:
                fcntl.flock(gpu_lock_handle.fileno(), fcntl.LOCK_UN)
                gpu_lock_handle.close()
            collect(args, cells, jobs)
    finally:
        stop_batch_logging(log_context)


if __name__ == "__main__":
    """python scripts/run_experiments.py \
        --tables main tcpaug vp vp_context seqlen component cost efficiency auxiliary \
        --datasets cicdarknet tcub safesurf2025 sc \
        --comparison-shots 5 10 20 \
        --gpu 1 \
        --q 15 \
        --adaptive-query \
        --dry-run
    """
    main()
