#!/usr/bin/env python3
"""Run or plan the paper's few-shot experiments (not native supervised training).

Select a method, dataset, table and optionally a single table cell. With
--dry-run, write runnable, grouped commands and a per-seed experiment matrix.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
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
sys.path.insert(0, str(ROOT))
from hypertor.core.run_directories import allocate_run_directory, new_run_id
DATASETS = ("cicdarknet", "tcub", "safesurf2025", "sc")
TABLES = (
    "main",
    "tcpaug",
    "vp",
    "component",
    "cost",
    "efficiency",
    "auxiliary",
)
DATA_PATHS = {
    "cicdarknet": "ISCX-Tor-NonTor-2017/TOR",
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
LENGTHS = (16, 32, 64, 128, 256, 512, 1024)
EFFICIENCY_SHOT = 10
EFFICIENCY_BASELINES = ("ProtoNet", "MAML", "MetaRockETC")
MAIN_AUGS = ("no_aug", "aug")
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
    inherited_log = os.environ.get("EXPERIMENT_BATCH_LOG")
    inherited_command = os.environ.get("EXPERIMENT_BATCH_COMMAND")
    reuse_nohup = os.environ.get("EXPERIMENT_BATCH_LOG_FROM_NOHUP") == "1"
    stamp = new_run_id()
    suffix = 0
    while True:
        tail = f"_{suffix}" if suffix else ""
        log_path = args.log_root / f"run_experiments_{stamp}{tail}.log"
        command_path = args.log_root / f"run_experiments_{stamp}{tail}.commands.txt"
        if command_path.exists():
            suffix += 1
            continue
        if reuse_nohup:
            if inherited_log:
                log_path = Path(inherited_log)
            if inherited_command:
                command_path = Path(inherited_command)
                command_path.parent.mkdir(parents=True, exist_ok=True)
            handle = None
            break
        try:
            handle = log_path.open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            suffix += 1
        else:
            break

    old_stdout, old_stderr = sys.stdout, sys.stderr
    if handle is not None:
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
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "CUBLAS_WORKSPACE_CONFIG",
    ):
        if name in os.environ:
            environment_lines.append(f"export {name}={shlex.quote(os.environ[name])}")
    if not (reuse_nohup and inherited_command and command_path.exists()):
        command_path.write_text(
            "HyperTor experiment launcher command:\n"
            + invocation
            + "\n\nRelevant environment:\n"
            + ("\n".join(environment_lines) if environment_lines else "(none recorded)")
            + "\n\nTraining/evaluation subcommands are executed internally.\n",
            encoding="utf-8",
        )
    print(f"[LOG] batch log: {log_path if not reuse_nohup or inherited_log else 'external stdout/stderr'}", flush=True)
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
    if handle is not None:
        handle.close()


COMPARISON_LAUNCHERS = {
    "MAML": "run_maml_all.sh",
    "ProtoNet": "run_protonet_all.sh",
    "MetaRockETC": "run_metarocketc_all.sh",
    "LEXNet": "run_lexnet_all.sh",
    "NetMamba": "run_netmamba_byte_all.sh",
    "NetMambaPlus": "run_netmambaplus_all.sh",
}


def method_name(value):
    names = {name.lower(): name for name in (*COMPARISON_LAUNCHERS, "Ours", "all")}
    names.update(hypertor="Ours", **{"netmamba+": "NetMambaPlus"})
    try:
        return names[value.lower()]
    except KeyError:
        if value.lower() == "hypertransformer":
            raise argparse.ArgumentTypeError(COMPARISON_UNAVAILABLE["HyperTransformer"])
        raise argparse.ArgumentTypeError(f"Unknown method: {value}")


def selected_baselines(args):
    method = getattr(args, "method", "all")
    if method == "Ours":
        return ()
    if method == "all":
        return args.comparison_models
    return (method,)


def model_python(args, model):
    override = getattr(args, "model_python", None)
    if override and args.method == model:
        value = os.path.expanduser(override)
        return os.path.abspath(value) if os.path.sep in value else value
    if model in ("NetMamba", "NetMambaPlus"):
        return pyenv_python(model.lower())
    return args.python or sys.executable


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


def valid_gpu_id(value):
    return value.isdigit() or value.startswith(("GPU-", "MIG-"))


def detect_gpus():
    """Return CUDA selectors, preserving an inherited visibility mask."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        # CUDA stops enumerating at the first invalid/negative selector.
        devices = []
        for part in visible.split(","):
            device = part.strip()
            if not valid_gpu_id(device) or device in devices:
                break
            devices.append(device)
        return devices

    # The launcher can run outside the model's Python environment, so do
    # not require PyTorch just to generate a command file.
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        indices = result.stdout.split()
        if indices and all(index.isdigit() for index in indices):
            # CUDA ordinals need not match nvidia-smi's device ordering.
            return [str(index) for index in range(len(indices))]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch

        return [str(index) for index in range(torch.cuda.device_count())]
    except (ImportError, OSError, RuntimeError):
        return []


def gpu_pool(args):
    """Return the selected CUDA device IDs for round-robin allocation."""
    if args.gpu == "-1":
        return ["-1"]
    raw = args.gpus or ([args.gpu] if args.gpu is not None else detect_gpus())
    values = [part.strip() for item in raw for part in str(item).split(",")]
    if not values:
        raise ValueError(
            "No CUDA devices detected; use --gpu -1 for CPU or "
            "--gpus to plan for another machine"
        )
    if any(not valid_gpu_id(value) for value in values):
        raise ValueError("--gpus must contain CUDA indices or GPU/MIG UUIDs")
    if len(values) != len(set(values)):
        raise ValueError("--gpus must not contain duplicate device IDs")
    return values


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
        for model in comparison_models_for_tables(args, dataset):
            if args.gpu == "-1" and model in ("NetMamba", "NetMambaPlus"):
                assigned[("baseline", dataset, model)] = None
            else:
                allocate(("baseline", dataset, model))
    return assigned


def comparison_specs_for_model(args, model, dataset=None):
    """Return the (shot, augmentation) cells required from one baseline."""
    specs = set()
    if "main" in args.tables and (dataset is None or dataset in args.datasets):
        augments = args.main_augs
        if model == "NetMamba":
            # The native byte representation has no compatible sequence Aug.
            augments = tuple(aug for aug in augments if aug == "no_aug")
        specs.update(
            (shot, aug)
            for shot in args.comparison_shots
            for aug in augments
        )
    if (
        "efficiency" in args.tables
        and model in EFFICIENCY_BASELINES
        and (dataset is None or dataset == "sc")
    ):
        # The efficiency table uses the 10-shot, NoAug checkpoint. If main is
        # also selected, this naturally reuses the same run.
        specs.add((EFFICIENCY_SHOT, "no_aug"))
    return tuple(sorted(specs))


def comparison_models_for_tables(args, dataset=None):
    """Baselines needed by the selected manuscript tables, in stable order."""
    return tuple(
        model
        for model in selected_baselines(args)
        if comparison_specs_for_model(args, model, dataset)
    )


def comparison_commands(args, cfg):
    """Render only the baseline jobs required by the selected manuscript tables."""
    if not any(comparison_models_for_tables(args, dataset) for dataset in args.datasets):
        return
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

    # Always emit one launcher per dataset. This keeps each generated command
    # file independently runnable and prevents one dataset's failure/cache from
    # obscuring another dataset's run.
    common_label_map = next(iter(label_maps)) if len(label_maps) == 1 else ""
    hypertor_python = args.python or sys.executable

    for dataset in args.datasets:
        if batchable:
            pcap, labels, label_map = "", "", common_label_map
        else:
            pcap, labels, label_map = path_specs[dataset]

        for model in comparison_models_for_tables(args, dataset):
            specs = comparison_specs_for_model(args, model, dataset)
            # Launchers accept a Cartesian product of SHOTS x AUGS. Group the
            # required cells by their exact augmentation set to avoid creating
            # unrequested shot/augmentation combinations (notably efficiency).
            groups = {}
            for shot in sorted({shot for shot, _ in specs}):
                augments = tuple(
                    aug for aug in MAIN_AUGS
                    if (shot, aug) in specs
                )
                if augments:
                    groups.setdefault(augments, []).append(shot)

            for augments, shots in groups.items():
                model_root = ROOT / "data" / "exps" / model
                env = {
                    "HYPERTOR_ROOT": str(ROOT),
                    "DATA_ROOT": str(args.data_root),
                    "CACHE_ROOT": str(args.cache_root),
                    "RESULT_ROOT": str(args.result_root / "comparisons" / model),
                    "EXPERIMENT_RESULT_ROOT_EXACT": "1",
                    "VAL_FRACTION": str(args.val_fraction),
                    "KEEP_BATCH_LOG": "0",
                    **({"LOG_ROOT": str(args.log_root)} if args.log_root else {}),
                    "DATASETS": dataset,
                    "DATA_PCAP_DIR": str(pcap),
                    "CLASS_LABELS": labels,
                    "LABEL_MAP": label_map,
                    "LABEL_MAP_ROOT": "",
                    "SHOTS": " ".join(map(str, shots)),
                    "SEEDS": " ".join(map(str, args.seeds)),
                    "AUGS": " ".join(augments),
                    "CUDA_VISIBLE_DEVICES": args.gpu or "0",
                    "PYTHON": model_python(args, model),
                    "SAMPLES_PER_LABEL": str(args.samples_per_label),
                    "Q_QUERY": str(args.q),
                    "ADAPTIVE_QUERY": str(int(args.adaptive_query)),
                    "TRAIN_FRACTION": str(args.train_fraction),
                    "SPLIT_SEED": str(args.split_seed),
                    "INCLUDE_UDP": str(int(args.include_udp)),
                    "PCAP_BACKEND": ("darkflow" if model == "NetMamba" else args.pcap_backend),
                    "PCAP_DEDUPLICATE": str(int(args.pcap_deduplicate)),
                    "IDLE_TIMEOUT": str(args.idle_timeout),
                    "ACTIVE_TIMEOUT": str(args.active_timeout),
                    "RECURSIVE": str(int(args.recursive)),
                }
                if model in ("MAML", "ProtoNet", "MetaRockETC", "NetMambaPlus"):
                    env["SEQLEN"] = str(args.seq_len)
                    env["PACKET_LIMIT"] = str(effective_packet_limit(args))
                elif model == "NetMamba":
                    # Native NetMamba consumes a fixed five-packet byte input;
                    # keep its raw cache cap at the historical 256 packets.
                    env["PACKET_LIMIT"] = "256"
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

                min_flow_packets = effective_min_flow_packets(args, model)
                env["MIN_FLOW_PACKETS"] = str(min_flow_packets)
                if model in ("NetMamba", "NetMambaPlus"):
                    # Keep the adapter's default model root unless the caller
                    # already supplied one. Python and checkpoint paths are
                    # inherited from the user's configured environment/launcher.
                    env["BYTE_BACKEND"] = "darkflow"
                    root_var = "NETMAMBA_ROOT" if model == "NetMamba" else "NETMAMBAPLUS_ROOT"
                    env[root_var] = os.environ.get(root_var, str(model_root))
                    env["PCAP_SAMPLING_SEED"] = str(args.sampling_seed)
                    checkpoint_names = (
                        ("NETMAMBA_CHECKPOINT", "CHECKPOINT")
                        if model == "NetMamba"
                        else (
                            "NETMAMBA_PLUS_CHECKPOINT",
                            "NETMAMBAPLUS_CHECKPOINT",
                            "CHECKPOINT",
                        )
                    )
                    for checkpoint_name in checkpoint_names:
                        checkpoint = os.environ.get(checkpoint_name)
                        if checkpoint:
                            env["CHECKPOINT"] = checkpoint
                            break
                    flags += [
                        "--val-episodes",
                        str(args.val_episodes if args.val_fraction else 0),
                        "--capacity-val-fraction", str(args.val_fraction),
                    ]
                    if model == "NetMambaPlus":
                        netmambaplus_python = model_python(args, model)
                        env.update(
                            # Cache preparation imports HyperTor and stays in
                            # Poetry; only the upstream model process uses its
                            # already configured dedicated Python environment.
                            PYTHON=hypertor_python,
                            HYPERTOR_PYTHON=hypertor_python,
                            NETMAMBAPLUS_PYTHON=netmambaplus_python,
                            SEQLEN=str(args.seq_len),
                            PACKET_LIMIT=str(effective_packet_limit(args)),
                        )
                    else:
                        netmamba_python = model_python(args, model)
                        env["PYTHON"] = netmamba_python
                        env["NETMAMBA_PYTHON"] = netmamba_python
                else:
                    flags += [
                        "--val-fraction",
                        str(args.val_fraction),
                        "--val-every",
                        str(args.val_every),
                        "--val-patience",
                        str(args.val_patience),
                        "--val-episodes",
                        str(args.val_episodes),
                    ]
                    # LEXNet's launcher consumes MIN_FLOW_PACKETS directly.
                    if model != "LEXNet":
                        flags += ["--drop-seq-len", str(min_flow_packets)]
                    if model == "LEXNet":
                        env["LEXNET_ROOT"] = str(model_root)
                        env["SEQLEN"] = str(effective_lexnet_seqlen(args))
                        env["PACKET_LIMIT"] = str(
                            args.lexnet_packet_limit or effective_lexnet_seqlen(args)
                        )
                        flags += ["--data-seed", str(args.sampling_seed)]
                    else:
                        baseline_height = 2 if model == "MetaRockETC" else 3
                        flags += [
                            "--height",
                            str(baseline_height),
                            "--pcap-sampling-seed",
                            str(args.sampling_seed),
                        ]
                        if model == "ProtoNet":
                            env["EASYFSL_ROOT"] = str(model_root)
                        elif model == "MetaRockETC":
                            env["METAROCKETC_ROOT"] = str(model_root)

                # Use the same selected TCP transformation and source-Flow
                # budget for compatible packet-sequence baselines. NoAug stays
                # clean because each adapter gates these flags behind --tcp-aug.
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
                elif model == "NetMambaPlus":
                    flags += [
                        "--ft-aug-variants", str(args.comparison_aug_variants),
                        *AUGMENTATION_FLAGS[args.full_aug],
                    ]

                command = ["bash", str(model_root / COMPARISON_LAUNCHERS[model]), *flags]
                yield dataset, model, env, command


def _strip_options(argv, options):
    """Remove selected options, including aliases, =values and nargs+ values."""
    result = []
    i = 0
    while i < len(argv):
        token = argv[i]
        name, eq, _ = token.partition("=")
        i += 1
        if name not in options:
            result.append(token)
            continue
        arity = options[name]
        if eq or not arity:
            continue
        if arity == 1:
            i += 1
        else:
            while i < len(argv) and not argv[i].startswith("--"):
                i += 1
    return result


_SELECTION_OPTIONS = {
    "--dry-run": 0, "--dryrun": 0, "--collect-only": 0,
    "--datasets": "+", "--dataset": "+", "--tables": "+", "--table": "+",
    "--method": 1, "--case": 1, "--gpus": "+", "--gpu": 1, "--python": 1,
    "--result-root": 1, "--output-dir": 1, "--run-id": 1, "--output-dir-exact": 0,
    "--report-root": 1, "--log-root": 1,
}


def planned_invocation(args, argv, *, datasets, tables, method, gpu, report_root,
                       case=None, shot=None, augments=None, collect=False):
    """Replay the same plan in its exact output namespace, not a new run ID."""
    options = dict(_SELECTION_OPTIONS)
    if method in COMPARISON_LAUNCHERS and not collect:
        options["--model-python"] = 1
    if shot is not None:
        options.update({"--comparison-shots": "+", "--shot": "+",
                        "--main-augs": "+", "--aug": "+"})
    flags = _strip_options(argv, options)
    flags += ["--method", method, "--datasets", *datasets, "--tables", *tables,
              "--output-dir", str(args.result_root), "--output-dir-exact", "--report-root", str(report_root),
              "--log-root", str(args.log_root), "--gpu", str(gpu), "--python", args.python]
    if method in COMPARISON_LAUNCHERS and not collect:
        flags += ["--model-python", model_python(args, method)]
    if case is not None:
        flags += ["--case", case]
    if shot is not None:
        flags += ["--comparison-shots", str(shot), "--main-augs", *augments]
    if collect:
        flags.append("--collect-only")
    return [args.python, str(Path(__file__).resolve()), *flags]


def _dataset_command_file(path, dataset):
    """Return the historical per-dataset entry point beside the manifest."""
    stem = path.name.removesuffix(".commands.txt")
    return path.with_name(f"{stem}_{dataset}.commands.txt")


def _tag_decimal(value):
    return str(value).replace(".", "p")


def effective_packet_limit(args):
    """Return the raw per-flow prefix cap for the selected model sequence."""
    requested = getattr(args, "packet_limit", None)
    value = max(256, int(args.seq_len)) if requested is None else int(requested)
    if not int(args.seq_len) <= value <= 1024:
        raise ValueError(
            f"packet_limit must be between seq_len ({args.seq_len}) and 1024"
        )
    return value


def effective_min_flow_packets(args, model=None):
    """Resolve the shared eligibility threshold, independent of input padding."""
    requested = int(getattr(args, "min_flow_packets", 5))
    return requested


def effective_lexnet_seqlen(args):
    """LEXNet keeps its paper default (20) unless a shared or local length is set."""
    value = getattr(args, "lexnet_seqlen", None)
    return 20 if value is None else int(value)


def _launcher_setting(name, default):
    """Mirror a launcher default while honoring an explicitly exported value."""
    return os.environ.get(name, str(default))


def comparison_split_tag(args, model):
    """Reconstruct the exact split tag emitted by each comparison launcher."""
    train = _tag_decimal(args.train_fraction)
    idle_timeout = args.idle_timeout
    active_timeout = args.active_timeout
    idle = _tag_decimal(idle_timeout)
    backend = "darkflow" if model == "NetMamba" else args.pcap_backend
    if model == "MetaRockETC":
        prefix = (
            f"samples{args.samples_per_label}_train{train}"
            f"_val{_tag_decimal(args.val_fraction)}_split{args.split_seed}"
        )
    else:
        prefix = f"samples{args.samples_per_label}_train{train}_split{args.split_seed}"
    if model == "LEXNet":
        lex_packet_limit = args.lexnet_packet_limit or effective_lexnet_seqlen(args)
        prefix += (
            f"_seqlen{effective_lexnet_seqlen(args)}_minflow{effective_min_flow_packets(args, model)}"
            f"_packet{lex_packet_limit}"
        )
    sweep_tag = "_sweep60" if model == "LEXNet" else ""
    prefix += (
        f"_backend{backend}_flowdarkflow_idle{idle}_active{active_timeout}{sweep_tag}"
        f"_udp{int(args.include_udp)}_dedup{int(args.pcap_deduplicate)}_"
    )

    if model == "MAML":
        suffix = (
            "clean_support_query_val_mamlref_v12_hypertransformer_batch_bn"
            f"_task{_launcher_setting('TASK_NUM', 32)}"
            f"_steps{_launcher_setting('TRAIN_STEPS', 10000)}"
            f"_wd{_tag_decimal(_launcher_setting('WEIGHT_DECAY', 0))}"
            f"_seqlen{args.seq_len}_packet{effective_packet_limit(args)}"
        )
    elif model == "ProtoNet":
        milestones = _launcher_setting("SCHEDULER_MILESTONES", "120 160").replace(" ", "_")
        suffix = (
            "clean_support_query_val_protonetref_v12_hypertransformer_batch_bn"
            f"_e{_launcher_setting('EPOCHS', 200)}"
            f"_ep{_launcher_setting('EPISODES_PER_EPOCH', 500)}"
            f"_task{_launcher_setting('TASK_NUM', 1)}"
            f"_lr{_tag_decimal(_launcher_setting('LEARNING_RATE', 0.01))}"
            f"_wd{_tag_decimal(_launcher_setting('WEIGHT_DECAY', 0.0005))}"
            f"_mom{_tag_decimal(_launcher_setting('MOMENTUM', 0.9))}"
            f"_ms{milestones}"
            f"_g{_tag_decimal(_launcher_setting('SCHEDULER_GAMMA', 0.1))}"
            f"_seqlen{args.seq_len}_packet{effective_packet_limit(args)}"
        )
    elif model == "MetaRockETC":
        suffix = f"clean_support_query_val_v9_seqlen{args.seq_len}_packet{effective_packet_limit(args)}"
    elif model == "LEXNet":
        suffix = "clean_support_query_val_v9_nominal_epoch_source"
    elif model == "NetMamba":
        suffix = "heldout_val_v10_nominal"
    elif model == "NetMambaPlus":
        sequence_tag = "seqdarkflow_v5_" if args.pcap_backend == "darkflow" else ""
        suffix = (
            f"size{_launcher_setting('SIZE_KEY', 'signed_sizes')}"
            f"_debias{_launcher_setting('DEBIAS', 'zero_ip_port')}_"
            f"{sequence_tag}flow_disjoint_support_query_val_v10_nominal_bibyte10x160"
            f"_seqlen{args.seq_len}_packet{effective_packet_limit(args)}"
        )
    else:
        raise ValueError(f"Unknown comparison model: {model}")

    tag = prefix + suffix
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
    """Collect only baseline results required by the selected table(s)."""
    values, rows = {}, []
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
        for model in comparison_models_for_tables(args, dataset):
            for shot, aug in comparison_specs_for_model(args, model, dataset):
                group = []
                for seed in args.seeds:
                    run_dir = comparison_result_dir(
                        args, model, dataset, shot, aug, seed
                    )
                    result = read_comparison_result(
                        run_dir, model, dataset, shot, aug, seed
                    )
                    group.append(result)
                    is_main_cell = (
                        "main" in args.tables
                        and shot in args.comparison_shots
                        and aug in args.main_augs
                    )
                    row = {
                        "kind": "baseline",
                        "table": "main" if is_main_cell else "efficiency",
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

                if group and all(result is not None for result in group):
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
    return values, rows


def _write_shell(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        "#!/usr/bin/env bash", "set -euo pipefail",
        f"cd -- {shlex.quote(str(Path.cwd()))}", "",
        *lines, "",
    ]), encoding="utf-8")
    path.chmod(0o755)
    return path


def save_dry_run_commands(path, args, cfg, cells, argv):
    """Split by dataset/table or dataset/baseline; one command per case/shot.

    Seeds stay grouped. The scripts are sequential by default, with optional
    per-GPU queues for safe parallel execution. Every command uses one result
    namespace, and partial reports have distinct paths.
    """
    batch_id = path.name.removesuffix(".commands.txt")
    root = path.with_name(f"{batch_id}_commands")
    gpu_assignments = command_gpu_plan(args, cells)
    group_files = {}
    dataset_files = []
    queues = {gpu: [] for gpu in gpu_pool(args)}
    # Do not build any run/checkpoint/cache directories in dry-run.
    reports = args.report_root or args.result_root

    for dataset in args.datasets:
        pcap, labels, label_map, _, _ = path_for(args, cfg, Run(dataset, args.k, args.seq_len))
        dataset_lines = [f"# Dataset: {dataset} | global labels: {labels}",
                         f"# PCAP: {pcap}", f"# Label map: {label_map}",
                         "# Run all groups below in sequence, or run a group script separately.", ""]
        for table in dict.fromkeys(args.tables):
            table_cells = [(key, runs) for key, runs in cells.items()
                           if key[0] == table and runs and runs[0].dataset == dataset]
            if not table_cells:
                continue
            key = ("ablation", dataset, table)
            gpu = gpu_assignments[key]
            lines = [f"# HyperTor | {dataset} | {table} | GPU {gpu}",
                     f"# {len(table_cells)} configurations; seeds: {' '.join(map(str, args.seeds))}", ""]
            for i, ((_, row, col), runs) in enumerate(table_cells, 1):
                run = runs[0]
                case = f"{row}:{col}"
                lines += [f"# {i}. {case} | K={run.k} T={run.t} aug={run.aug} VP={run.vp} aux={run.aux or 'none'} U={run.u} profile={run.profile}",
                          shlex.join(planned_invocation(
                              args, argv, datasets=[dataset], tables=[table], method="Ours", gpu=gpu,
                              case=case, report_root=reports / "partial" / dataset / "ours" / table / f"{row}_{col}",
                          )), ""]
            group_files[key] = _write_shell(root / dataset / "ours" / f"{table}.sh", lines)
            queues[gpu].append(group_files[key])
            dataset_lines.append(shlex.join(["bash", str(group_files[key])]))

        for model in comparison_models_for_tables(args, dataset):
            key = ("baseline", dataset, model)
            gpu = gpu_assignments[key]
            if gpu is None:
                dataset_lines.append(f"# DISABLED {model}: CUDA required.")
                continue
            specs = comparison_specs_for_model(args, model, dataset)
            lines = [f"# {model} | {dataset} | GPU {gpu}",
                     f"# Model Python: {model_python(args, model)}",
                     f"# Seeds: {' '.join(map(str, args.seeds))}", ""]
            for shot in sorted({shot for shot, _ in specs}):
                augments = [aug for aug in MAIN_AUGS if (shot, aug) in specs]
                main = ("main" in args.tables and shot in args.comparison_shots
                        and any(aug in args.main_augs for aug in augments))
                efficiency = ("efficiency" in args.tables and dataset == "sc"
                              and model in EFFICIENCY_BASELINES and shot == EFFICIENCY_SHOT)
                tables = (["main"] if main else []) + (["efficiency"] if efficiency else [])
                # Efficiency may add NoAug even if only Aug was requested for main.
                main_augs = [aug for aug in augments if aug in args.main_augs] if main else ["no_aug"]
                lines += [f"# {shot}-shot | {' / '.join(augments)} | {' + '.join(tables)}",
                          shlex.join(planned_invocation(
                              args, argv, datasets=[dataset], tables=tables, method=model, gpu=gpu,
                              shot=shot, augments=main_augs,
                              report_root=reports / "partial" / dataset / model / f"{shot}shot",
                          )), ""]
            group_files[key] = _write_shell(root / dataset / "baselines" / f"{model}.sh", lines)
            queues[gpu].append(group_files[key])
            dataset_lines.append(shlex.join(["bash", str(group_files[key])]))
        if args.method == "all" and ("main" in args.tables or ("efficiency" in args.tables and dataset == "sc")):
            dataset_lines.append("# BLOCKED HyperTransformer: no runnable adapter in this checkout.")
        if not any(key[1] == dataset for key in group_files):
            dataset_lines.append("# No runnable experiments for this dataset and selection.")
        dataset_files.append(_write_shell(_dataset_command_file(path, dataset), dataset_lines))

    all_file = _write_shell(root / "run_all.sh", ["# Sequential execution (safe default)."] +
                            [shlex.join(["bash", str(item)]) for item in dataset_files])
    queue_files = []
    for gpu, files in queues.items():
        if files:
            queue_files.append(_write_shell(root / f"gpu_{gpu}.sh", [f"# GPU {gpu}: sequential queue."] +
                                            [shlex.join(["bash", str(item)]) for item in files]))
    collect_cmd = planned_invocation(
        args, argv, datasets=args.datasets, tables=args.tables, method=args.method,
        gpu=args.gpu, report_root=reports, case=args.case, collect=True,
    )
    collect_file = _write_shell(root / "collect.sh", [shlex.join(collect_cmd)])
    manifest = [
        "# Few-shot experiment command index (no training or preprocessing performed).",
        f"# Shared result directory: {args.result_root}",
        "# Run EITHER run_all.sh, individual dataset/group scripts, OR one queue per GPU.",
        "# Do not run overlapping selections simultaneously. No duplicate nohup logs are created.",
        "# Individual cases retain all selected seeds; the experiment matrix lists each seed.",
        "", "# All experiments", shlex.join(["bash", str(all_file)]),
        "", "# Dataset entry points", *[shlex.join(["bash", str(item)]) for item in dataset_files],
        "", "# Individual experiment groups",
        *[shlex.join(["bash", str(item)]) for item in group_files.values()],
        "", "# Optional parallel queues (one process per GPU)",
        *[shlex.join(["bash", str(item)]) for item in queue_files],
        "", "# After all selected experiments finish, collect results:",
        shlex.join(["bash", str(collect_file)]), "# " + shlex.join(collect_cmd), "",
    ]
    path.write_text("\n".join(manifest), encoding="utf-8")
    return group_files, dataset_files, all_file, collect_file, queue_files


def save_experiment_matrix(path, args, cells, jobs, command_files):
    """Write an auditable per-run matrix for native, baseline and blocked jobs."""
    command_by_group = command_files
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
                    "command_file": str(command_by_group.get(("ablation", run.dataset, table), "")),
                    "gpu": gpu_assignments.get(("ablation", run.dataset, table)),
                    "reuse_efficiency": False,
                }
            )

    comparison_shots = (
        args.comparison_shots
        if "main" in args.tables
        else ([EFFICIENCY_SHOT] if "efficiency" in args.tables else [])
    )
    for dataset in args.datasets:
        for model in comparison_models_for_tables(args, dataset):
            command_file = str(command_by_group.get(("baseline", dataset, model), ""))
            for shot, aug in comparison_specs_for_model(args, model, dataset):
                is_main_cell = (
                    "main" in args.tables
                    and shot in args.comparison_shots
                    and aug in args.main_augs
                )
                table = "main" if is_main_cell else "efficiency"
                for seed in args.seeds:
                    status, reason = "scheduled", ""
                    if args.gpu == "-1" and model in ("NetMamba", "NetMambaPlus"):
                        status = "disabled"
                        reason = "This baseline requires CUDA."
                    records.append(
                        {
                            "kind": "baseline",
                            "table": table,
                            "row": f"{shot}-{aug}",
                            "column": dataset,
                            "dataset": dataset,
                            "model": model,
                            "k": shot,
                            "seq_len": effective_lexnet_seqlen(args) if model == "LEXNet" else (5 if model == "NetMamba" else args.seq_len),
                            "aug": aug,
                            "vp": "native",
                            "aux": "",
                            "u": 0,
                            "profile": False,
                            "seed": seed,
                            "status": status,
                            "reason": reason,
                            "run_dir": str(
                                comparison_result_dir(args, model, dataset, shot, aug, seed)
                            ),
                            "command_file": command_file,
                            "gpu": gpu_assignments.get(("baseline", dataset, model)),
                            "reuse_efficiency": (
                                "efficiency" in args.tables
                                and model in EFFICIENCY_BASELINES
                                and shot == EFFICIENCY_SHOT
                                and aug == "no_aug"
                            ),
                        }
                    )

        # HyperTransformer is listed in the manuscript but has no runnable
        # adapter in this checkout. Keep the missing table cells explicit.
        blocked_cells = []
        if args.method == "all" and "main" in args.tables:
            blocked_cells.extend(
                ("main", shot, aug)
                for shot in args.comparison_shots
                for aug in args.main_augs
            )
        if args.method == "all" and "efficiency" in args.tables and dataset == "sc":
            blocked_cells.append(("efficiency", EFFICIENCY_SHOT, "no_aug"))
        for table, shot, aug in blocked_cells:
            records.append(
                {
                    "kind": "baseline",
                    "table": table,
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
                    "command_file": "",
                    "gpu": None,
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
            "pcap_backend": args.pcap_backend,
            "pcap_flow_mode": "darkflow",
            "pcap_idle_timeout": args.idle_timeout,
            "pcap_active_timeout": args.active_timeout,
            "comparison_val_patience": args.val_patience,
            "drop_seq_len": effective_min_flow_packets(args),
            "include_udp": args.include_udp,
            "adaptive_kq": args.adaptive_query,
            "method": args.method,
            "result_root": str(args.result_root),
            "hypertor_python": args.python,
            "netmamba_python": model_python(args, "NetMamba"),
            "netmambaplus_python": model_python(args, "NetMambaPlus"),
            "gpu_pool": gpu_pool(args),
            "gpu_allocation": "round_robin_across_dataset_table_and_baseline_groups",
            "comparison_models": comparison_models_for_tables(args),
            "main_augs": args.main_augs,
            "comparison_pcap_policies": {
                model: {
                    "pcap_backend": args.pcap_backend,
                    "pcap_flow_mode": "darkflow",
                }
                for model in comparison_models_for_tables(args)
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
                "views_per_selected_source_flow": args.comparison_aug_variants,
                "source_flow_rows_are_duplicated": False,
                "clean_vs_augmented_sampling_probability": 0.5,
                "validation_and_test_augmented": False,
                "budget": (
                    "all_eligible_training_tcp_flows"
                    if args.simulation_samples == 0
                    else args.simulation_samples
                ),
            },
            "netmambaplus_augmentation_policy": {
                "scope": "episode_support_fine_tuning_only",
                "modalities": ["packet_size", "iat"],
                "byte_augmentation": False,
                "query_augmentation": False,
                "clean_vs_augmented_sampling_probability": 0.5,
                "views_per_tcp_support_flow": args.comparison_aug_variants,
            },
            "auxiliary_budget_unit": "total_per_episode_before_token_dropout",
            "max_prob_remove_unlabeled": MAX_PROB_REMOVE_UNLABELED,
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
        "PYENV_ROOT",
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
    combined_path = out / "run.log"  # legacy combined log name
    experiment_path = out / "experiment.log"
    command_line = shlex.join(command)
    start = datetime.now().astimezone().isoformat(timespec="seconds")
    started = time.monotonic()
    header = (
        f"\n[{start}] {phase.upper()} START\nCOMMAND: {command_line}\nCWD: {ROOT}\n"
    )

    with (
        phase_path.open("w", encoding="utf-8") as phase_log,
        combined_path.open("a", encoding="utf-8") as combined_log,
        experiment_path.open("a", encoding="utf-8") as experiment_log,
    ):
        combined_logs = (combined_log, experiment_log)
        phase_log.write(header)
        phase_log.flush()
        for log in combined_logs:
            log.write(header)
            log.flush()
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
                for log in combined_logs:
                    log.write(line)
                    log.flush()
                sys.stdout.write(line)
            return_code = process.wait()
        except BaseException as exc:
            failure = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {phase.upper()} ERROR: {exc!r}\n"
            phase_log.write(failure)
            for log in combined_logs:
                log.write(failure)
            phase_log.flush()
            for log in combined_logs:
                log.flush()
            print(failure, end="", flush=True)
            raise

        elapsed = time.monotonic() - started
        footer = (
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
            f"{phase.upper()} FINISH exit_code={return_code} elapsed_seconds={elapsed:.3f}\n"
        )
        phase_log.write(footer)
        for log in combined_logs:
            log.write(footer)
        phase_log.flush()
        for log in combined_logs:
            log.flush()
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
    """Map only the manuscript's Results-section table cells to HyperTor runs."""
    cells = {}
    if getattr(args, "method", "all") not in ("all", "Ours"):
        return cells

    def add(table, row, col, dataset, k, t, **kw):
        case = getattr(args, "case", None)
        if (table in args.tables and dataset in args.datasets
                and (case is None or case in (row, f"{row}:{col}"))):
            cells[table, row, col] = tuple(
                Run(dataset, k, t, seed=s, **kw) for s in args.seeds
            )

    # Table: augmentation strategies. The manuscript reports no SC result.
    for d in DATASETS[:3]:
        for aug in AUGS:
            add("tcpaug", aug, d, d, args.k, args.seq_len, aug=aug)

    # Table: fixed versus variable prototype allocation.
    for d in DATASETS:
        for vp in (*[f"fixed{i}" for i in range(1, 6)], "variable"):
            add("vp", vp, d, d, args.k, args.seq_len, aug=args.full_aug, vp=vp)

    # Table: all-method comparison, with the selected NoAug/Aug columns.
    for d in DATASETS:
        for k in args.comparison_shots:
            for aug in args.main_augs:
                model_aug = "NoAug" if aug == "no_aug" else args.full_aug
                add(
                    "main",
                    f"{k}-{model_aug}",
                    d,
                    d,
                    k,
                    args.seq_len,
                    aug=model_aug,
                    vp="variable",
                )

    # Table: factorial component ablation on SC.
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

    # Table: sequence-length computational profile on SC.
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

    # Table: unlabeled auxiliary-flow selection and budget ablation on SC.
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

    # Table: efficiency on SC, fixed at 10-shot and T=32. Baseline runs are
    # selected separately and reuse their main-table 10-shot/NoAug outputs.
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
    raw_packet_limit = max(effective_packet_limit(args), run.t)
    if raw_packet_limit > 1024:
        raise ValueError(f"run sequence length {run.t} exceeds packet limit cap 1024")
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
        f"--samples_transformer={n * run.k + run.u}",
        f"--samples_cnn={n * args.q}",
        f"--eval_batch_size={n * args.q}",
        f"--seqlen={run.t}",
        f"--flows_shape={args.height},{run.t}",
        f"--shared_input_dim={args.height}",
        f"--tcpsim_target_seq_len={run.t}",
        f"--drop_seq_len={effective_min_flow_packets(args)}",
        f"--samples_per_label={args.samples_per_label}",
        "--newold_flows=1",
        "--num_flows=1",
        f"--pcap_backend={args.pcap_backend}",
        f"--pcap_idle_timeout={args.idle_timeout}",
        f"--pcap_active_timeout={args.active_timeout}",
        f"--pcap_packet_limit={raw_packet_limit}",
        boolean("pcap_deduplicate", args.pcap_deduplicate),
        "--pcap_strict_labels=true",
        boolean("pcap_recursive", args.recursive),
        boolean("include_udp", args.include_udp),
        f"--pcap_sampling_seed={args.sampling_seed}",
        f"--pcap_train_fraction={args.train_fraction}",
        f"--pcap_val_fraction={args.val_fraction}",
        boolean("pcap_adaptive_query", args.adaptive_query),
        f"--pcap_val_every={args.val_every}",
        f"--pcap_val_episodes={args.val_episodes}",
        f"--pcap_split_seed={args.split_seed}",
        "--shuffle_labels_seed=0",
        f"--experiment_seed={run.seed}",
        f"--eval_seed={args.eval_seed}",
        f"--train_steps={args.train_steps}",
        f"--steps_between_saves={args.save_every}",
        f"--learning_rate={args.lr}",
        f"--optimizer={args.optimizer}",
        f"--learning_momentum={args.learning_momentum}",
        f"--learning_rate_decay_steps={args.lr_decay_steps}",
        f"--learning_rate_decay_rate={args.lr_decay_rate}",
        "--dropout_rate=0.0",
        "--cnn_dropout_rate=0.0",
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
        f"--shared_feature_extractor={args.shared_feature_extractor}",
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
        f"--unlabeled_samples_per_episode={run.u}",
        f"--data_unlabeled_pcap_dir={aux_train}",
        f"--num_task_evals={args.eval_episodes}",
        "--num_eval_batches=1",
        f"--profile_episodes={args.profile_episodes}",
        f"--profile_warmup={args.profile_warmup}",
        "--use_ddp=false",
        # Keep GPU placement out of checkpoint identity; execute() sets the mask.
        "--gpus=visible",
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
    pcap, labels, label_map, aux_train, aux_test = path_for(args, cfg, run)
    model_input = {
        "feature_names": ["pkt_dir_seq", "pkt_len_seq", "pkt_usec_seq"],
        "representation": "packet_direction_size_and_relative_time_sequence",
        "layout": "NCHW",
        "channels": 3,
        "sequence_length": run.t,
        "packet_limit": max(effective_packet_limit(args), run.t),
        "minimum_flow_packets": effective_min_flow_packets(args),
    }
    data_identity = {
        "pcap_root": str(pcap),
        "label_map": label_map or None,
        "labels": parse_label_spec(labels),
        "aux_train_root": aux_train or None,
        "aux_test_root": aux_test or None,
    }
    split_config = {
        "protocol": "original_flow_train_validation_test_and_episode_disjoint",
        "train_fraction": args.train_fraction,
        "validation_fraction": args.val_fraction,
        "split_seed": args.split_seed,
        "pcap_backend": args.pcap_backend,
        "pcap_flow_mode": "darkflow",
        "idle_timeout": args.idle_timeout,
        "active_timeout": args.active_timeout,
        "include_udp": args.include_udp,
    }
    manifest = {
        "schema": "hypertor.experiment-manifest",
        "schema_version": 1,
        "method": "HyperTor",
        "dataset": run.dataset,
        "run": dataclasses.asdict(run),
        "flags": flags,
        "code_sha256": version,
        "model_input": model_input,
        "data": data_identity,
        "split": split_config,
    }
    # Prevent two incompatible configurations from sharing checkpoints.
    tag = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    out = (
        args.result_root
        / "runs"
        / run.dataset
        / f"{run.k}shot_T{run.t}_{run.aug}_{run.vp}_U{run.u}_{tag}"
    )
    flags += [f"--train_log_dir={out}", "--run_dir_exact=true"]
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
        CUDA_VISIBLE_DEVICES=args.gpu or "0",
    )
    commands_path = write_run_commands(out, train, evaluate, env)
    metadata = {
        "schema": "hypertor.run-metadata",
        "schema_version": 1,
        "status": "started",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": "HyperTor",
        "dataset": run.dataset,
        "cwd": str(ROOT),
        "host": socket.gethostname(),
        "python": train[0],
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", ""),
        "environment": {
            name: env[name]
            for name in (
                "PATH",
                "LD_LIBRARY_PATH",
                "CUDA_HOME",
                "CONDA_PREFIX",
                "VIRTUAL_ENV",
                "PYENV_ROOT",
                "CUDA_VISIBLE_DEVICES",
                "PYTHONPATH",
                "PYTHONUNBUFFERED",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG",
            )
            if name in env
        },
        "command": {"train": train, "evaluate": evaluate},
        "commands_file": "commands.sh",
        "manifest_file": "manifest.json",
        "data_metadata_file": "data_metadata.json",
        "config": {"run": manifest["run"], "flags": manifest["flags"]},
    }
    data_metadata = {
        "schema": "hypertor.data-metadata",
        "schema_version": 1,
        "method": "HyperTor",
        "dataset": run.dataset,
        "data_status": "available",
        **manifest["data"],
        "model_input": manifest["model_input"],
        "split": manifest["split"],
    }
    (out / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (out / "data_metadata.json").write_text(
        json.dumps(data_metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[RUN] {out}", flush=True)
    run_phase("train", train, out, env)
    run_phase("evaluate", evaluate, out, env)
    if read_result(out, manifest) is None:
        raise RuntimeError(f"Missing/invalid result: {out}")
    result_payload = json.loads((out / "eval/results.json").read_text(encoding="utf-8"))
    data_metadata["observed_splits"] = {
        name: {
            key: value
            for key, value in payload.items()
            if key in ("count", "num_flows", "num_samples", "class_counts", "labels")
        }
        for name, payload in result_payload.get("datasets", {}).items()
        if isinstance(payload, dict)
    }
    data_metadata["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    (out / "data_metadata.json").write_text(
        json.dumps(data_metadata, indent=2) + "\n", encoding="utf-8"
    )
    metadata.update(
        {
            "status": "completed",
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "result_files": ["eval/results.json", "training_cost.json"],
            "result_sha256": {
                name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in ("eval/results.json", "training_cost.json")
                if (out / name).is_file()
            },
        }
    )
    (out / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    with (out / "run.log").open("a", encoding="utf-8") as log:
        log.write(
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] RUN COMPLETE\n"
        )



def execute_comparisons(args, commands):
    """Execute the same baseline groups shown by dry-run, in the shared root."""
    import fcntl

    for dataset, model, env, command in commands:
        if args.gpu == "-1" and model in ("NetMamba", "NetMambaPlus"):
            print(f"[DISABLED] {model}/{dataset}: CUDA required", flush=True)
            continue
        env = dict(env, CUDA_VISIBLE_DEVICES=args.gpu,
                   BATCH_COMMAND_DIR=str(args.log_root / "baselines" / dataset / model))
        lock_dir = args.result_root / "comparisons" / model
        lock_dir.mkdir(parents=True, exist_ok=True)
        with (lock_dir / f".{dataset}.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            # Refuse overwrites in an explicitly shared namespace. Use a new
            # output directory or select another shot/augmentation/seed.
            for shot in map(int, env["SHOTS"].split()):
                for aug in env["AUGS"].split():
                    for seed in map(int, env["SEEDS"].split()):
                        out = comparison_result_dir(args, model, dataset, shot, aug, seed)
                        if out.exists() and any(out.iterdir()):
                            raise RuntimeError(f"Baseline output already exists: {out}; use a new --output-dir or select missing cases.")
            print(f"[BASELINE] {model}/{dataset} shots={env['SHOTS']} aug={env['AUGS']} seeds={env['SEEDS']}", flush=True)
            print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *command]), flush=True)
            subprocess.run(command, cwd=ROOT, env={**os.environ, **env}, check=True)

def collect(args, cells, jobs):
    report_root = args.report_root or args.result_root
    report_root.mkdir(parents=True, exist_ok=True)
    # First collection retains the canonical report paths. Subsequent or
    # simultaneous collections get separate snapshots, never rewrite tables.
    try:
        if (report_root / "results.csv").exists() or any(report_root.glob("*.tex")):
            raise FileExistsError(report_root)
        with (report_root / ".reports-started").open("x", encoding="utf-8") as marker:
            marker.write(new_run_id() + "\n")
    except FileExistsError:
        report_root = allocate_run_directory(report_root / "reports")
    args.report_root = report_root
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
        if method == "NetMamba" and aug == "aug":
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
    for k in args.comparison_shots or SHOTS:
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
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--method", type=method_name, choices=("all", "Ours", *COMPARISON_LAUNCHERS),
                   default="all", help="Few-shot method (case-insensitive; hypertor/ours or all)")
    p.add_argument("--tables", "--table", nargs="+", choices=TABLES, default=list(TABLES))
    p.add_argument("--datasets", "--dataset", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--case", help="For --method ours and one table: row or row:column (e.g. fixed3 or 101:10)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--cache-root", "--cache-dir", type=Path, default=ROOT / "data")
    p.add_argument("--data-pcap-dir", type=Path, help="PCAP override for one dataset")
    p.add_argument("--labels", help="Global class IDs override for one dataset")
    p.add_argument("--label-map", type=Path, help="Label-map override for one dataset")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--result-root", type=Path, default=ROOT / "results/ablation",
                        help="Base directory; creates runs/<run-id> for new invocations")
    output.add_argument("--output-dir", type=Path, help="Result root; creates runs/<run-id> by default")
    p.add_argument("--output-dir-exact", action="store_true", help="Share an exact planned batch directory; existing case results are protected")
    p.add_argument(
        "--run-id",
        help="Select a timestamped run under RESULT_ROOT/runs for --collect-only.",
    )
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
    p.add_argument("--model-python", help="Override the training interpreter for one baseline method")
    p.add_argument(
        "--python",
        default=None,
        help=(
            "HyperTor/Poetry interpreter. Defaults to `poetry env info --executable` "
            "for this checkout, then the current interpreter if Poetry is unavailable."
        ),
    )
    p.add_argument(
        "--gpu",
        default=None,
        help="One CUDA index or UUID; -1 for CPU. Defaults to automatic GPU detection.",
    )
    p.add_argument(
        "--gpus",
        nargs="+",
        default=None,
        help=(
            "Explicit CUDA IDs for dry-run command generation, allocated round-robin "
            "across all dataset/table/baseline processes (e.g. --gpus 0 1). "
            "Defaults to all detected/visible GPUs; direct runs use the first device."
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
        "--comparison-shots", "--shot",
        type=int,
        nargs="+",
        choices=SHOTS,
        default=list(SHOTS),
        help="Shots for the main table and its comparison commands (default: 5 10 20)",
    )
    p.add_argument(
        "--main-augs", "--aug",
        nargs="+",
        choices=MAIN_AUGS,
        default=list(MAIN_AUGS),
        help="Main-table augmentation columns to schedule (default: no_aug aug)",
    )
    p.add_argument(
        "--comparison-models",
        nargs="+",
        choices=tuple(COMPARISON_LAUNCHERS),
        default=list(COMPARISON_LAUNCHERS),
        help=(
            "Runnable baselines to schedule/collect for main and efficiency "
            "tables (default: all six available baselines)."
        ),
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
    p.add_argument("--seq-len", "--seqlen", dest="seq_len", type=int, default=32)
    p.add_argument("--packet-limit", type=int, default=None, help="Raw packets retained per flow; defaults to max(256, --seq-len).")
    p.add_argument("--full-aug", choices=AUGS[1:], default="SimAll")
    p.add_argument("--full-u", type=int, choices=US, default=3)
    p.add_argument("--train-steps", type=int, default=60000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--optimizer",
        choices=("sgd", "adamw"),
        default="sgd",
        help="SGD matches the original HyperTransformer; AdamW is an explicit alternative.",
    )
    p.add_argument("--learning-momentum", type=float, default=0.0)
    p.add_argument("--lr-decay-steps", type=int, default=10000)
    p.add_argument("--lr-decay-rate", type=float, default=1.0)
    p.add_argument(
        "--shared-feature-extractor",
        choices=("none", "2-layer", "3-layer", "4-layer", "2-layer-bn", "3-layer-bn"),
        default="3-layer",
        help=(
            "Shared flow feature extractor. The default omits extra BatchNorm; "
            "*-bn variants remain available as explicit ablations."
        ),
    )
    p.add_argument("--push-start", type=int, default=10000)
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
    p.add_argument(
        "--min-flow-packets",
        type=int,
        default=5,
        help=(
            "Minimum real packets per original flow, shared by all baselines."
        ),
    )
    p.add_argument(
        "--lexnet-min-flow-packets", type=int, default=None,
        help="Deprecated: use --min-flow-packets (shared by all methods)",
    )
    p.add_argument(
        "--lexnet-seqlen", "--lexnet-seq-len", dest="lexnet_seqlen", type=int, default=None,
        help="LEXNet packet sequence length (16..1024); defaults to an explicitly supplied --seq-len, otherwise 20",
    )
    p.add_argument(
        "--lexnet-packet-limit", type=int, default=None,
        help="Raw packets retained per LEXNet flow; defaults to --lexnet-seqlen",
    )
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
    p.add_argument("--val-patience", type=int, default=20,
                   help="Consecutive non-improving validation checks for episodic baselines with early stopping.")
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--sampling-seed", type=int, default=2026)
    p.add_argument("--seeds", "--seed", nargs="+", type=int, default=list(range(2026, 2031)))
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-udp", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--pcap-backend", choices=("darkflow",), default="darkflow")
    p.add_argument("--pcap-deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--idle-timeout", type=float, default=30.0)
    p.add_argument("--active-timeout", type=int, default=120)
    p.add_argument("--lexnet-idle-timeout", type=float, default=None, help="Deprecated: use --idle-timeout")
    p.add_argument("--lexnet-active-timeout", type=int, default=None, help="Deprecated: use --active-timeout")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", "--dryrun", action="store_true")
    mode.add_argument("--collect-only", action="store_true")
    return p


def main():
    p = parser()
    argv = sys.argv[1:]
    args = p.parse_args(argv)
    if args.method not in ("all", "Ours") and not any(
        token.split("=", 1)[0] in ("--tables", "--table") for token in argv
    ):
        args.tables = ["main"]
    if args.case and (args.method != "Ours" or len(args.tables) != 1):
        p.error("--case requires --method ours and exactly one --table")
    if args.model_python and args.method in ("all", "Ours"):
        p.error("--model-python requires one baseline; use --python for HyperTor")
    if (args.data_pcap_dir or args.labels or args.label_map) and len(args.datasets) != 1:
        p.error("--data-pcap-dir/--labels/--label-map require exactly one dataset")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.tables)) != len(args.tables):
        p.error("Datasets and tables must not contain duplicates")
    if args.output_dir and args.run_id:
        p.error("--output-dir and --run-id are mutually exclusive")
    if args.output_dir_exact and not args.output_dir:
        p.error("--output-dir-exact requires --output-dir")
    shared_seq_len_was_set = any(
        token in ("--seq-len", "--seqlen")
        or token.startswith("--seq-len=")
        or token.startswith("--seqlen=")
        for token in argv
    )
    if args.lexnet_seqlen is None and shared_seq_len_was_set:
        args.lexnet_seqlen = args.seq_len
    if args.lexnet_seqlen is None:
        args.lexnet_seqlen = 20
    try:
        args.packet_limit = effective_packet_limit(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.gpu is not None and args.gpu != "-1" and not valid_gpu_id(args.gpu):
        p.error("Use a single CUDA index, GPU/MIG UUID or -1")
    if args.gpu == "-1" and args.gpus:
        p.error("Use --gpu -1 for CPU runs; do not combine it with --gpus")
    if args.gpus and not (args.dry_run or args.collect_only):
        p.error("--gpus is for --dry-run command allocation; direct runs use --gpu")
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
        or min(args.val_every, args.val_episodes, args.val_patience) < 1
        or not 0 < args.train_fraction < 1
        or not 0 <= args.val_fraction < 1
        or not 16 <= args.seq_len <= 1024
        or not 2 <= effective_min_flow_packets(args) <= args.seq_len
        or not args.seq_len <= args.packet_limit <= 1024
        or not 2 <= effective_min_flow_packets(args, "LEXNet") <= effective_lexnet_seqlen(args)
        or not 16 <= effective_lexnet_seqlen(args) <= 1024
        or not effective_lexnet_seqlen(args) <= (args.lexnet_packet_limit or effective_lexnet_seqlen(args)) <= 1024
        or (args.n_way is not None and args.n_way < 2)
        or args.samples_per_label < 0
        or args.simulation_samples < 0
        or not 1 <= args.comparison_aug_variants <= 4
        or not args.comparison_shots
        or len(set(args.comparison_shots)) != len(args.comparison_shots)
        or not args.main_augs
        or len(set(args.main_augs)) != len(args.main_augs)
        or not args.comparison_models
        or len(set(args.comparison_models)) != len(args.comparison_models)
    ):
        p.error("Invalid experiment sizes or train fraction")
    for old, shared in ((args.lexnet_min_flow_packets, args.min_flow_packets),
                        (args.lexnet_idle_timeout, args.idle_timeout),
                        (args.lexnet_active_timeout, args.active_timeout)):
        if old is not None and old != shared:
            p.error("LEXNet must use shared eligibility and flow timeout settings; remove conflicting --lexnet-* options")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Seeds must be unique and nonnegative")
    for name in ("data_root", "cache_root", "result_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.base_result_root = args.result_root

    # An ordinary invocation always gets a new batch namespace. Only planned
    # case scripts or collection opt into an existing exact path.
    if args.output_dir is not None:
        args.base_result_root = args.output_dir.expanduser().resolve()
        args.result_root = args.base_result_root
    if args.output_dir is not None and (args.output_dir_exact or args.collect_only):
        args.run_id = args.result_root.name
    elif not args.collect_only:
        if args.run_id:
            p.error("--run-id is only valid with --collect-only")
        args.result_root = (args.base_result_root / "runs" / new_run_id() if args.dry_run
                            else allocate_run_directory(args.base_result_root / "runs"))
        args.run_id = args.result_root.name
    else:
        if args.run_id:
            args.result_root = args.result_root / "runs" / args.run_id
        elif not (args.result_root / "comparisons").is_dir():
            run_root = args.result_root / "runs"
            candidates = (
                sorted(
                    (path for path in run_root.iterdir() if path.is_dir()),
                    key=lambda path: path.name,
                )
                if run_root.is_dir()
                else []
            )
            if not candidates:
                p.error(
                    "No timestamped result runs found; pass --run-id or the exact run directory."
                )
            args.result_root = candidates[-1]
        args.run_id = args.result_root.name

    try:
        if args.collect_only and args.gpu is None and not args.gpus:
            # Collection needs no CUDA hardware; GPU identity is not a run flag.
            args.gpu = "0"
        devices = gpu_pool(args)
    except ValueError as exc:
        p.error(str(exc))
    args.gpu = devices[0]
    if not (args.dry_run or args.collect_only) and args.gpu == "-1" and args.method in ("NetMamba", "NetMambaPlus"):
        p.error(f"{args.method} requires CUDA")
    # Resolve once so command scripts and the experiment matrix agree.
    args.gpus = devices if args.dry_run and devices != ["-1"] else None

    args.python = resolve_hypertor_python(args.python)

    if args.report_root is not None:
        args.report_root = args.report_root.expanduser().resolve()
        if not (args.output_dir_exact or args.collect_only):
            args.report_root = args.report_root / "runs" / args.run_id
    args.log_root = (
        args.log_root.expanduser().resolve()
        if args.log_root
        else (args.base_result_root / "_logs").resolve()
    )
    log_context = start_batch_logging(args)
    try:
        cfg = read_config(args.paths_config)
        if args.data_pcap_dir or args.labels or args.label_map:
            cfg = dict(cfg)
            dataset_cfg = dict(cfg.get(args.datasets[0], {}))
            for name, value in (("pcap", args.data_pcap_dir), ("labels", args.labels), ("label_map", args.label_map)):
                if value is not None:
                    dataset_cfg[name] = str(value)
            cfg[args.datasets[0]] = dataset_cfg
        cells = plan(args)
        version = code_hash()
        jobs = {r: job(args, cfg, r, version) for rs in cells.values() for r in rs}
        baseline_commands = list(comparison_commands(args, cfg))
        if not cells and not baseline_commands:
            p.error("No runnable experiments match --method/--tables/--datasets/--case/--aug")

        print(f"{len(cells)} HyperTor table cells / {len(jobs)} unique HyperTor runs; "
              f"{len(baseline_commands)} baseline launcher groups", flush=True)
        print(f"[RESULT ROOT] {args.result_root}", flush=True)
        print(f"[LOG] command plan/log: {log_context[3]}", flush=True)
        if not args.collect_only:
            print(f"[GPU] selected devices: {','.join(gpu_pool(args))}", flush=True)
        if args.dry_run:
            groups, dataset_files, all_file, collect_file, queue_files = save_dry_run_commands(
                log_context[3], args, cfg, cells, argv
            )
            matrix_json, matrix_csv, matrix_counts = save_experiment_matrix(
                log_context[3], args, cells, jobs, groups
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
            for command_file in dataset_files:
                print(f"[DRY-RUN] dataset commands: {command_file}", flush=True)
            print(f"[DRY-RUN] {len(groups)} experiment group scripts; run all: bash {all_file}", flush=True)
            for queue_file in queue_files:
                print(f"[DRY-RUN] optional GPU queue: bash {queue_file}", flush=True)
            print(f"[DRY-RUN] collect: bash {collect_file}", flush=True)
            return

        try:
            if not args.collect_only:
                for run, spec in jobs.items():
                    execute(args, cfg, run, spec)
                execute_comparisons(args, baseline_commands)
        finally:
            collect(args, cells, jobs)
    finally:
        stop_batch_logging(log_context)


if __name__ == "__main__":
    """
    python scripts/run_experiments.py \
        --method all \
        --datasets cicdarknet tcub safesurf2025 sc \
        --tables main tcpaug vp component auxiliary cost efficiency \
        --gpus 0 1 \
        --output-dir results/fewshot/paper \
        --dry-run
    """
    main()
