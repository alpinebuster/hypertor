"""Adaptive K/Q counts and runnable command plans (no real PCAP or GPU)."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hypertor.core.episode_capacity import (
    apply_adaptive_query,
    plan_from_split_counts,
    plan_queries,
    query_metadata,
)
from hypertor.core.baseline_validation import partition_training
from scripts import run_experiments as launcher


def test_hypertor_and_all_baseline_plans_agree():
    plan = plan_queries({0: 188, 1: 45}, [0, 1], [0, 1], 5, 15, 0.8, 0.25)
    args = SimpleNamespace(
        adaptive_query=True, k_shot=5, q_query=15, train_fraction=0.8
    )
    apply_adaptive_query(args, {0: 150, 1: 36}, {0: 38, 1: 9}, val_fraction=0.25)
    assert plan["k_shot_by_class"] == args.episode_plan["k_shot_by_class"]
    assert plan["q_query_by_class"] == args.episode_plan["q_query_by_class"]
    assert args.q_query == 15 and args.k_shot == 5  # requested settings are preserved
    assert args.k_shot_by_class == {0: 5, 1: 5}
    assert args.q_query_by_class == {0: 15, 1: 4}
    metadata = query_metadata(args)
    assert metadata["requested_k_shot"] == 5
    assert metadata["requested_q_query"] == 15
    assert metadata["q_query_by_class"] == {"0": 15, "1": 4}


def test_flow_views_do_not_expand_capacity_and_partition_remains_disjoint():
    train_ids = np.array([f"flow-{i}" for i in range(36)])
    ids = np.concatenate([train_ids, train_ids])
    data = np.arange(len(ids))[:, None]
    args = SimpleNamespace(
        adaptive_query=True, k_shot=5, q_query=15, train_fraction=0.8
    )
    apply_adaptive_query(args, {1: len(np.unique(ids))}, {1: 9}, val_fraction=0.25)
    required = {1: args.k_shot_by_class[1] + args.q_query_by_class[1]}
    _, fit_groups, _, _, _, val_groups = partition_training(
        {1: data}, {1: ids}, [1], 0.25, 2026, required
    )
    assert len(set(fit_groups[1])) == 27 and len(set(val_groups[1])) == 9
    assert not set(fit_groups[1]) & set(val_groups[1])


@pytest.mark.parametrize("val_fraction", [0, 0.25])
def test_keep_q_if_possible_and_fixed_k_mode(val_fraction):
    assert (
        plan_from_split_counts({0: 160}, {0: 40}, 5, 15, 0.8, val_fraction)[
            "effective_q_query"
        ]
        == 15
    )
    with pytest.raises(ValueError, match="10-shot needs at least 11"):
        plan_from_split_counts({0: 36}, {0: 9}, 10, 15, 0.8, val_fraction)


def test_adaptive_episode_reduces_q_then_k_per_class_only_when_needed():
    args = SimpleNamespace(
        adaptive_query=True, k_shot=20, q_query=15, train_fraction=0.8
    )
    apply_adaptive_query(
        args,
        {0: 80, 2: 30, 3: 80},
        {0: 20, 2: 8, 3: 40},
        val_fraction=0.25,
    )
    assert args.k_shot == 20 and args.q_query == 15
    assert args.k_shot_by_class == {0: 19, 2: 7, 3: 20}
    assert args.q_query_by_class == {0: 1, 2: 1, 3: 15}
    plan = args.episode_plan
    assert plan["requested_k_shot"] == 20
    assert plan["requested_q_query"] == 15
    assert plan["per_class"]["2"]["capacity"] == 8
    assert plan["per_class"]["2"]["effective_k_shot"] == 7
    assert plan["per_class"]["2"]["effective_q_query"] == 1
    assert plan["per_class"]["3"]["effective_k_shot"] == 20
    assert plan["per_class"]["3"]["effective_q_query"] == 15

    # Re-applying the planner must not overwrite the original request metadata.
    apply_adaptive_query(
        args, {0: 80, 2: 30, 3: 80}, {0: 20, 2: 8, 3: 40}, val_fraction=0.25
    )
    assert args.episode_plan["requested_k_shot"] == 20
    assert args.episode_plan["requested_q_query"] == 15


def test_adaptive_episode_fails_only_when_one_support_and_query_cannot_fit():
    with pytest.raises(ValueError, match="at least 2 distinct flows"):
        plan_from_split_counts({2: 2}, {2: 1}, 20, 15, 0.8, 0.25, adapt_k=True)


def test_dry_run_writes_background_commands_per_dataset(tmp_path):
    datasets = ("cicdarknet", "sc")
    subprocess.run(
        [
            sys.executable,
            str(launcher.ROOT / "scripts/run_experiments.py"),
            "--tables",
            "tcpaug",
            "--datasets",
            *datasets,
            "--gpu",
            "1",
            "--adaptive-query",
            "--comparison-shots",
            "5",
            "10",
            "--dry-run",
            "--result-root",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
    )

    log_root = tmp_path / "_logs"
    manifest_candidates = [
        path
        for path in log_root.glob("*.commands.txt")
        if not any(
            path.name.endswith(f"_{dataset}.commands.txt") for dataset in datasets
        )
    ]
    assert len(manifest_candidates) == 1
    manifest = manifest_candidates[0]
    manifest_text = manifest.read_text()

    for dataset in datasets:
        (command_file,) = log_root.glob(f"*_{dataset}.commands.txt")
        subprocess.run(["bash", "-n", str(command_file)], check=True)
        lines = command_file.read_text().splitlines()
        if dataset == "cicdarknet":
            assert f"--datasets {dataset}" in "\n".join(lines)
        else:
            assert f"tcpaug: no experiments for {dataset}; not launched." in "\n".join(lines)

        launch_lines = [
            line
            for line in lines
            if line.startswith("nohup ") and line.rstrip().endswith("&")
        ]
        # TCP-Aug is a Results table only for CICDarknet, TCUB and SafeSurf;
        # it must not start any baseline comparison launchers.
        expected_launches = 1 if dataset == "cicdarknet" else 0
        assert len(launch_lines) == expected_launches
        assert all(' > "$LOG_DIR/' in line and " 2>&1 &" in line for line in launch_lines)
        ablation_lines = [
            line for line in launch_lines if "scripts/run_experiments.py" in line
        ]
        assert len(ablation_lines) == expected_launches
        if ablation_lines:
            assert "--gpu 1" in ablation_lines[0]
            assert "CUDA_VISIBLE_DEVICES=1" in ablation_lines[0]
            assert "--adaptive-query" in ablation_lines[0]
            assert "--pcap-backend darkflow" in ablation_lines[0]
        comparison_lines = [line for line in launch_lines if "bash " in line]
        assert comparison_lines == []
        if dataset == "sc":
            assert "tcpaug: no experiments for sc; not launched." in "\n".join(lines)
        assert all("--dry-run" not in line for line in launch_lines)
        assert str(command_file) in manifest_text


@pytest.mark.parametrize("auto", [False, True])
def test_dry_run_allocates_two_gpus_and_generates_supervised_commands(
    tmp_path, monkeypatch, auto
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5" if auto else "0,1")
    devices = ("2", "5") if auto else ("0", "1")
    subprocess.run(
        [
            sys.executable,
            str(launcher.ROOT / "scripts/run_experiments.py"),
            "--dry-run",
            *([] if auto else ["--gpus", *devices]),
            "--include-supervised",
            "--datasets", "sc",
            "--tables", "main",
            "--seeds", "2026",
            "--comparison-shots", "5", "10",
            "--python", "/poetry/env/bin/python",
            "--result-root", str(tmp_path),
        ],
        check=True,
        capture_output=True,
    )
    (command_file,) = (tmp_path / "_logs").glob("*_sc.commands.txt")
    subprocess.run(["bash", "-n", str(command_file)], check=True)
    lines = command_file.read_text().splitlines()
    launches = [line for line in lines if line.startswith("nohup ") and line.endswith("&")]
    assert len(launches) == 1 + len(launcher.COMPARISON_LAUNCHERS) + 3

    ablation = next(line for line in launches if "scripts/run_experiments.py" in line)
    assert f"--gpu {devices[0]}" in ablation
    assert "--adaptive-query" in ablation
    assert f"CUDA_VISIBLE_DEVICES={devices[0]}" in ablation

    comparison = [line for line in launches if "data/exps/supervised/" not in line and "bash " in line]
    supervised = [line for line in launches if "data/exps/supervised/" in line]
    assert len(comparison) == len(launcher.COMPARISON_LAUNCHERS)
    assert len(supervised) == 3
    gpu_counts = {
        gpu: sum(
            f"CUDA_VISIBLE_DEVICES={gpu}" in shlex.split(line)
            for line in launches
        )
        for gpu in devices
    }
    assert gpu_counts == dict.fromkeys(devices, 5)
    assert all(
        token not in command_file.read_text()
        for token in ("GPU_LOCK_FILE", "flock", "--gpu-lock-file", "gpu_locks")
    )
    plus_fewshot = next(line for line in comparison if "run_netmambaplus_all.sh" in line)
    assert "HYPERTOR_PYTHON=/poetry/env/bin/python" in plus_fewshot
    assert "NETMAMBAPLUS_PYTHON=" in plus_fewshot
    assert all("HYPERTOR_PYTHON=/poetry/env/bin/python" in line for line in supervised)
    assert any("METHODS=lexnet" in line and "LEXNET_PYTHON=/poetry/env/bin/python" in line for line in supervised)
    assert any("METHODS=netmamba" in line and "NETMAMBA_PYTHON=" in line for line in supervised)
    assert any("METHODS=netmambaplus" in line and "NETMAMBAPLUS_PYTHON=" in line for line in supervised)
    # The dry-run artifact is one independently runnable command file per
    # dataset; individual jobs are background commands within that file.
    table_command = ablation
    assert "--datasets sc" in table_command and "--tables main" in table_command
    assert "--adaptive-query" in table_command

    assert not (tmp_path / "runs").exists()

    datasets = ("sc",)
    log_root = tmp_path / "_logs"
    matrix_paths = list(log_root.glob("*.experiment_matrix.json"))
    assert len(matrix_paths) == 1
    matrix = json.loads(matrix_paths[0].read_text())
    assert matrix["protocol"]["gpu_pool"] == list(devices)
    assert matrix["protocol"]["pcap_backend"] == "darkflow"
    assert matrix["protocol"]["pcap_flow_mode"] == "darkflow"
    assert matrix["protocol"]["pcap_idle_timeout"] == 30.0
    assert matrix["protocol"]["pcap_active_timeout"] == 120
    assert matrix["protocol"]["comparison_val_patience"] == 20
    assert matrix["protocol"]["comparison_pcap_policies"]["NetMamba"] == {
        "pcap_backend": "darkflow", "pcap_flow_mode": "darkflow"
    }
    assert matrix["protocol"]["comparison_pcap_policies"]["NetMambaPlus"] == {
        "pcap_backend": "darkflow", "pcap_flow_mode": "darkflow"
    }
    assert matrix["protocol"]["effective_split"] == [0.72, 0.08, 0.2]
    assert matrix["protocol"]["comparison_shots"] == [5, 10]
    assert matrix["protocol"]["training_seeds"] == [2026]
    assert matrix["protocol"]["zero_aug_budget_means_all_tcp_flows"] is True
    assert matrix["protocol"]["augmentation_policy"] == {
        "scope": "outer_training_partition_only",
        "protocols": ["TCP"],
        "views_per_selected_source_flow": 2,
        "source_flow_rows_are_duplicated": False,
        "clean_vs_augmented_sampling_probability": 0.5,
        "validation_and_test_augmented": False,
        "budget": "all_eligible_training_tcp_flows",
    }
    baseline_example = next(
        row
        for row in matrix["records"]
        if row["kind"] == "baseline"
        and row["model"] == "MAML"
        and row["dataset"] == "sc"
        and row["k"] == 5
        and row["aug"] == "no_aug"
        and row["seed"] == 2026
    )
    assert baseline_example["gpu"] == devices[1]
    assert baseline_example["run_dir"].endswith(
        "sc/5shot/no_aug/samples0_train0p8_split2026_backenddarkflow_flowdarkflow_"
        "idle30p0_active120_udp0_dedup1_clean_support_query_val_mamlref_v11_hypertransformer_batch_bn_task32_steps10000_wd0_"
        "seqlen32_packet256_adaptivekq15_samples0/seed2026"
    )
    plus = [row for row in matrix["records"] if row["model"] == "NetMambaPlus"]
    assert len(plus) == 4
    assert {row["aug"] for row in plus} == {"no_aug", "aug"}
    assert all(row["status"] == "scheduled" and row["run_dir"] for row in plus)
    blocked = [
        row
        for row in matrix["records"]
        if row["model"] == "HyperTransformer"
    ]
    assert len(blocked) == len(datasets) * 2 * 2
    assert all(row["status"] == "blocked" for row in blocked)


@pytest.mark.parametrize(
    "argv",
    [[], ["--tables", *launcher.TABLES], ["--tables=main"]],
)
def test_split_table_invocation_retains_other_flags(argv):
    argv = [
        *argv, "--datasets=sc", "--gpu", "1", "--q", "15",
        "--comparison-shots", "5", "10", "20", "--dry-run",
    ]
    launcher.parser().parse_args(argv)
    for table in launcher.TABLES:
        command = launcher._invocation_for_dataset(argv, "sc", table)
        parsed = launcher.parser().parse_args(command[2:])
        assert parsed.tables == [table]
        assert parsed.datasets == ["sc"]
        assert parsed.gpu == "1" and parsed.q == 15
        assert parsed.comparison_shots == [5, 10, 20]
        assert not parsed.dry_run


def test_dry_run_splits_every_table_and_isolates_reports(tmp_path):
    argv = [
        "--tables", *launcher.TABLES,
        "--datasets", *launcher.DATASETS,
        "--gpu", "1", "--q", "15", "--adaptive-query",
        "--comparison-shots", "5", "10", "20",
        "--result-root", str(tmp_path), "--dry-run",
    ]
    subprocess.run(
        [sys.executable, str(launcher.ROOT / "scripts/run_experiments.py"), *argv],
        check=True, capture_output=True,
    )
    base = {"main", "tcpaug", "vp"}
    expected = {
        "cicdarknet": base,
        "tcub": base,
        "safesurf2025": base,
        "sc": {"main", "vp", "component", "cost", "efficiency", "auxiliary"},
    }
    reports = set()
    for dataset in launcher.DATASETS:
        (path,) = (tmp_path / "_logs").glob(f"*_{dataset}.commands.txt")
        subprocess.run(["bash", "-n", str(path)], check=True)
        text = path.read_text()
        launched = set()
        represented = []
        for line in text.splitlines():
            if "scripts/run_experiments.py" not in line or "nohup " not in line:
                continue
            active = line.startswith("nohup ")
            command = shlex.split(line.removeprefix("# ").split(' > ', 1)[0])
            assert command[1:3] == ["env", "CUDA_VISIBLE_DEVICES=1"]
            args = launcher.parser().parse_args(command[5:])
            assert len(args.tables) == 1 and args.datasets == [dataset]
            table = args.tables[0]
            represented.append(table)
            assert args.result_root == tmp_path and args.report_root not in reports
            reports.add(args.report_root)
            assert args.gpu == "1" and args.q == 15 and args.adaptive_query
            assert args.comparison_shots == [5, 10, 20]
            assert args.pcap_backend == "darkflow" and not args.dry_run
            assert f'"$LOG_DIR/ablation_{table}.log"' in line
            if active:
                launched.add(table)
                assert f'"$LOG_DIR/ablation_{table}.pid"' in text
        assert represented == [table for table in launcher.TABLES if table in expected[dataset]]
        assert launched == expected[dataset]
        assert sum(line.startswith("nohup env ") and " bash " in line for line in text.splitlines()) == len(launcher.COMPARISON_LAUNCHERS)
    assert not (tmp_path / "runs").exists()
    (manifest,) = [path for path in (tmp_path / "_logs").glob("*.commands.txt")
                   if not any(path.name.endswith(f"_{d}.commands.txt") for d in launcher.DATASETS)]
    assert "--collect-only" in manifest.read_text()


def test_collect_can_write_independent_reports(tmp_path):
    args = launcher.parser().parse_args([
        "--tables", "tcpaug", "--datasets", "cicdarknet",
        "--result-root", str(tmp_path / "shared"),
        "--report-root", str(tmp_path / "report"),
    ])
    launcher.collect(args, {}, {})
    assert (args.report_root / "results.csv").is_file()
    assert (args.report_root / "tcpaug.tex").is_file()
    assert not (args.result_root / "results.csv").exists()


def test_shared_run_is_locked_before_checking_existing_result(tmp_path, monkeypatch):
    import fcntl

    out = tmp_path / "shared-run"
    manifest = {"run": "same"}
    spec = (out, manifest, [], [])
    calls = []

    def read_result(path, actual_manifest):
        assert path == out and actual_manifest == manifest
        # A second file descriptor cannot acquire the lock while execute()
        # is inside its critical section, even in the same process.
        with out.with_name(f".{out.name}.lock").open("a") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(path)
        return {"accuracy": 1.0}

    monkeypatch.setattr(launcher, "read_result", read_result)
    launcher.execute(None, None, None, spec)
    launcher.execute(None, None, None, spec)
    assert calls == [out, out]
    assert not out.exists()  # Complete shared runs are not retrained.
    with out.with_name(f".{out.name}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_experiment_launcher_defaults_to_all_eligible_and_adaptive_kq():
    args = launcher.parser().parse_args(["--datasets", "sc", "--dry-run"])
    assert args.samples_per_label == 0
    assert args.adaptive_query is True
    assert args.pcap_backend == "darkflow"
    assert args.include_udp is False and args.pcap_deduplicate is True
    assert (args.idle_timeout, args.active_timeout, args.val_patience) == (30.0, 120, 20)
    assert args.train_fraction == 0.8
    assert args.val_fraction == 0.1
    assert args.simulation_samples == 0
    assert args.comparison_shots == [5, 10, 20]
    assert args.comparison_aug_variants == 2
    assert args.eval_episodes == 1000
    assert args.seeds == [2026, 2027, 2028, 2029, 2030]
    fixed = launcher.parser().parse_args(
        ["--datasets", "sc", "--dry-run", "--no-adaptive-query"]
    )
    assert fixed.adaptive_query is False


@pytest.mark.parametrize("backend", ["darkflow"])
def test_experiment_pcap_backend_forwarded_and_isolated(backend):
    args = launcher.parser().parse_args(["--datasets", "sc", "--dry-run", "--pcap-backend", backend])
    run = launcher.Run("sc", 5, 32)
    out, manifest, train, evaluate = launcher.job(args, {}, run, "test")
    for command in (train, evaluate):
        assert f"--pcap_backend={backend}" in command
        assert "--pcap_idle_timeout=120.0" in command
        assert "--pcap_active_timeout=3600" in command
        assert not any(flag.startswith("--pcap_flow_mode") for flag in command)
    for _, model, env, _ in launcher.comparison_commands(args, {}):
            assert env["PCAP_BACKEND"] == backend
            if model in {"NetMamba", "NetMambaPlus"}:
                assert env["BYTE_BACKEND"] == "scapy"
            assert "MIN_FLOW_PACKETS" in env
        assert (env["IDLE_TIMEOUT"], env["ACTIVE_TIMEOUT"]) == ("30.0", "120")
        tag = launcher.comparison_split_tag(args, model)
        assert f"_backend{effective}_flowdarkflow_" in tag
    if backend != "darkflow":
        native = launcher.parser().parse_args(["--datasets", "sc", "--dry-run"])
        assert out != launcher.job(native, {}, run, "test")[0]


def test_plan_covers_paper_experiment_families_and_auxiliary_controls():
    args = launcher.parser().parse_args(["--dry-run"])
    cells = launcher.plan(args)
    tables = {key[0] for key in cells}
    assert set(launcher.TABLES) <= tables
    assert sum(key[0] == "main" for key in cells) == 4 * 3 * 2
    assert not any(key[0] in {"vp_context", "seqlen"} for key in cells)
    tcpaug_runs = [
        run for key, runs in cells.items() if key[0] == "tcpaug" for run in runs
    ]
    assert {run.dataset for run in tcpaug_runs} == {
        "cicdarknet", "tcub", "safesurf2025"
    }
    assert sum(key[0] == "efficiency" for key in cells) == 2
    assert sum(key[0] == "auxiliary" for key in cells) == 1 + 3 * 6

    for key, runs in cells.items():
        if key[0] == "auxiliary":
            for run in runs:
                assert run.aug == "NoAug"
                assert run.vp == "off"
        if key[0] == "main":
            for run in runs:
                assert run.vp == "variable"
                assert run.u == 0


def test_collect_populates_baseline_main_and_efficiency_tables(tmp_path):
    args = launcher.parser().parse_args(
        [
            "--datasets",
            "sc",
            "--tables",
            "main",
            "efficiency",
            "--result-root",
            str(tmp_path),
        ]
    )
    metrics = {
        "meta_model_params_m": 0.5,
        "target_params_m": 0.6,
        "gpu_hours": 1.0,
        "adaptation_ms": 2.0,
        "query_ms_per_episode": 3.0,
        "eval_peak_memory_gb": 4.0,
    }
    for model in ("ProtoNet", "MAML", "MetaRockETC"):
        for aug in ("no_aug", "aug"):
            for index, seed in enumerate(args.seeds):
                output = launcher.comparison_result_dir(
                    args, model, "sc", 10, aug, seed
                )
                output.mkdir(parents=True, exist_ok=True)
                result = {
                    "dataset": "sc",
                    "k_shot": 10,
                    "accuracy_pct": 80.0 + index + (1.0 if aug == "aug" else 0.0),
                    "train_tcp_aug": aug == "aug",
                    "config": {"seed": seed},
                    **metrics,
                }
                (output / "results.json").write_text(json.dumps(result))

    launcher.collect(args, {}, {})
    main_tex = (tmp_path / "main.tex").read_text()
    efficiency_tex = (tmp_path / "efficiency.tex").read_text()

    # Five seeds are averaged, and both augmentation columns are populated.
    assert "82.00\\%" in main_tex
    assert "83.00\\%" in main_tex
    assert "N/A" in main_tex  # NetMamba has no compatible sequence augmentation.
    assert "MAML & 0.5000 & 0.6000 & 1.0000 & 2.0000 & 3.0000 & 4.0000" in efficiency_tex
    assert "MACs" not in efficiency_tex
    assert "HyperTransformer" in efficiency_tex


def test_baseline_commands_use_full_selected_augmentation_and_budget():
    args = launcher.parser().parse_args(["--datasets", "sc", "--dry-run"])
    commands = {
        model: (env, command)
        for _, model, env, command in launcher.comparison_commands(args, {})
    }
    for model in ("MAML", "ProtoNet", "MetaRockETC"):
        command = commands[model][1]
        assert command[command.index("--simulation-samples-perclass") + 1] == "0"
        assert command[command.index("--simulation-views-per-flow") + 1] == "2"
        assert {"--nagle", "--shift", "--loss"} <= set(command)
    for model in ("MAML", "ProtoNet", "MetaRockETC", "LEXNet"):
        command = commands[model][1]
        assert command[command.index("--val-patience") + 1] == "20"
    lexnet = commands["LEXNet"][1]
    assert lexnet[lexnet.index("--aug-variants") + 1] == "2"
    assert lexnet[lexnet.index("--val-fraction") + 1] == "0.1"
    netmambaplus_env = commands["NetMambaPlus"][0]
    assert netmambaplus_env["AUGS"] == "no_aug aug"
    assert commands["NetMambaPlus"][1][commands["NetMambaPlus"][1].index("--ft-aug-variants") + 1] == "2"

    ours_run = launcher.Run("sc", 5, args.seq_len, aug="SimAll", vp="off")
    ours = launcher.base_flags(args, {}, ours_run)
    assert "--simulation_views_per_flow=2" in ours


def test_single_operation_augmentation_disables_default_nagle_for_loss():
    args = launcher.parser().parse_args(
        ["--datasets", "sc", "--full-aug", "SimLoss", "--dry-run"]
    )
    commands = {
        model: (env, command)
        for _, model, env, command in launcher.comparison_commands(args, {})
    }
    maml = commands["MAML"][1]
    assert "--no-nagle" in maml
    assert "--no-shift" in maml
    assert "--loss" in maml
    assert {"--no-nagle", "--no-shift", "--loss"} <= set(commands["NetMambaPlus"][1])
    netmambaplus_env = commands["NetMambaPlus"][0]
    assert netmambaplus_env["AUGS"] == "no_aug aug"
    assert commands["NetMambaPlus"][1][commands["NetMambaPlus"][1].index("--ft-aug-variants") + 1] == "2"


def test_comparison_commands_use_method_native_feature_heights():
    args = launcher.parser().parse_args(["--datasets", "sc", "--dry-run"])
    commands = {
        model: command
        for _, model, _, command in launcher.comparison_commands(args, {})
    }
    assert commands["MAML"][commands["MAML"].index("--height") + 1] == "3"
    assert commands["ProtoNet"][commands["ProtoNet"].index("--height") + 1] == "3"
    assert commands["MetaRockETC"][commands["MetaRockETC"].index("--height") + 1] == "2"


def test_all_comparison_launchers_default_to_adaptive_kq_and_recursive_inventory():
    for model, script in launcher.COMPARISON_LAUNCHERS.items():
        path = launcher.ROOT / "data" / "exps" / model / script
        source = path.read_text()
        expected_default = 0 if model == "MetaRockETC" else 1
        assert f': "${{ADAPTIVE_QUERY:={expected_default}}}"' in source
        assert "adaptive_args+=(--adaptive-query)" in source
        assert "adaptive_args+=(--no-adaptive-query)" in source
        assert ': "${RECURSIVE:=1}"' in source
        assert ': "${IDLE_TIMEOUT:=30}"' in source
        assert ': "${ACTIVE_TIMEOUT:=120}"' in source
        assert "--no-recursive" in source


def test_direct_comparison_adapters_default_to_recursive_inventory():
    adapters = {
        "MAML": "maml_tor.py",
        "ProtoNet": "protonet_tor.py",
        "MetaRockETC": "metarocketc_tor.py",
        "LEXNet": "lexnet_tor.py",
        "NetMamba": "netmamba_byte_tor.py",
        "NetMambaPlus": "prepare_netmambaplus_tor.py",
    }
    for model, script in adapters.items():
        source = (
            launcher.ROOT / "data" / "exps" / model / script
        ).read_text()
        assert 'p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)' in source


@pytest.mark.parametrize("model", list(launcher.COMPARISON_LAUNCHERS))
def test_generated_shell_launcher_passes_adaptive_flag(model, tmp_path):
    """Exercise real Bash loop and flag forwarding with a mock Python binary."""
    import os

    args = launcher.parser().parse_args(
        [
            "--datasets",
            "sc",
            "--adaptive-query",
            "--comparison-shots",
            "5",
            "--seeds",
            "2026",
            "--dry-run",
            "--result-root",
            str(tmp_path / "results"),
        ]
    )
    _, _, env_overrides, cmd = next(
        item for item in launcher.comparison_commands(args, {}) if item[1] == model
    )
    env = os.environ.copy()
    env.update(env_overrides)
    # A direct NetMamba shell launch must also accept a global native request.
    if model == "NetMamba":
        env["PCAP_BACKEND"] = "darkflow"
    bash_index = cmd.index("bash")
    # The standalone adaptive launcher also defaults to all flows and recursive inventory.
    env.pop("SAMPLES_PER_LABEL", None)
    env.pop("RECURSIVE", None)
    fake = tmp_path / "mock-python"
    fake.write_text(
        f"#!{sys.executable}\nimport os, json, sys\nfrom pathlib import Path\n"
        'with open(os.environ["CALLS"], "a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'if "--print-cache-path" in sys.argv: print(os.environ["DUMMY_CACHE"])\n'
    )
    fake.chmod(0o755)
    cache = tmp_path / "mock.npz"
    cache.touch()
    env.update(
        PYTHON=str(fake),
        HYPERTOR_PYTHON=str(fake),
        NETMAMBA_PYTHON=str(fake),
        NETMAMBAPLUS_PYTHON=str(fake),
        DATA_PCAP_DIR=str(tmp_path),
        CHECKPOINT=str(cache),
        DUMMY_CACHE=str(cache),
        CALLS=str(tmp_path / "calls.jsonl"),
    )
    subprocess.run(
        cmd[bash_index:], env=env, cwd=launcher.ROOT, check=True, capture_output=True
    )
    calls = [
        json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()
    ]
    jobs = [call for call in calls if "--k-shot" in call]
    expected_jobs = 1 if model == "NetMamba" else (4 if model == "NetMambaPlus" else 2)
    assert len(jobs) == expected_jobs
    for job in jobs:
        if model == "NetMamba":
            assert "--pcap-backend" not in job
        elif model != "NetMambaPlus":
            assert job[job.index("--pcap-backend") + 1] == "darkflow"
        assert "--adaptive-query" in job
        assert job[job.index("--q-query") + 1] == "15"
        assert job[job.index("--k-shot") + 1] == "5"
        if model != "NetMambaPlus":
            assert job[job.index("--samples-per-label") + 1] == "0"
            assert "--recursive" in job
    if model == "NetMambaPlus":
        preparations = [call for call in calls if "--print-cache-path" in call]
        assert len(preparations) == 2
        ft_jobs = [call for call in calls if "--print-cache-path" not in call]
        assert len(ft_jobs) == 2
        assert sum("--tcp-aug" in call for call in ft_jobs) == 1
        assert all(call[call.index("--aug-variants") + 1] == "0" for call in preparations)
        assert all(
            "--k-shot" in call
            and "--adaptive-query" in call
            and "--recursive" in call
            and call[call.index("--pcap-backend") + 1] == "darkflow"
            and call[call.index("--samples-per-label") + 1] == "0"
            for call in preparations
        )


def test_fewshot_python_environments_are_split_between_poetry_and_pyenv():
    args = launcher.parser().parse_args(["--datasets", "sc", "--tables", "main"])
    args.python = "/poetry/env/bin/python"
    commands = list(launcher.comparison_commands(args, launcher.read_config(None)))
    envs = {model: env for _, model, env, _ in commands}

    for model in ("MAML", "ProtoNet", "MetaRockETC", "LEXNet"):
        assert envs[model]["PYTHON"] == args.python
    assert envs["NetMamba"]["PYTHON"].endswith("/versions/netmamba/bin/python")
    assert envs["NetMamba"]["NETMAMBA_PYTHON"] == envs["NetMamba"]["PYTHON"]
    assert envs["NetMambaPlus"]["PYTHON"] == args.python
    assert envs["NetMambaPlus"]["HYPERTOR_PYTHON"] == args.python
    assert envs["NetMambaPlus"]["NETMAMBAPLUS_PYTHON"].endswith(
        "/versions/netmambaplus/bin/python"
    )
    assert envs["NetMambaPlus"]["NETMAMBA_PYTHON"] == envs["NetMambaPlus"]["NETMAMBAPLUS_PYTHON"]


def test_supervised_python_environments_are_method_specific():
    args = launcher.parser().parse_args(["--datasets", "sc", "--tables", "main"])
    args.python = "/poetry/env/bin/python"
    commands = list(launcher.supervised_commands(args, launcher.read_config(None), "sc"))
    envs = {method: env for method, env, _ in commands}

    assert set(envs) == {"lexnet", "netmamba", "netmambaplus"}
    assert all((env["IDLE_TIMEOUT"], env["ACTIVE_TIMEOUT"]) == ("30.0", "120") for env in envs.values())
    assert envs["lexnet"]["LEXNET_PYTHON"] == args.python
    assert envs["lexnet"]["HYPERTOR_PYTHON"] == args.python
    assert envs["netmamba"]["NETMAMBA_PYTHON"].endswith(
        "/versions/netmamba/bin/python"
    )
    assert envs["netmambaplus"]["HYPERTOR_PYTHON"] == args.python
    assert envs["netmambaplus"]["NETMAMBAPLUS_PYTHON"].endswith(
        "/versions/netmambaplus/bin/python"
    )


def test_gpu_allocation_is_global_round_robin():
    args = launcher.parser().parse_args(
        [
            "--dry-run",
            "--gpus", "0", "1",
            "--datasets", "cicdarknet", "tcub",
            "--tables", "main", "tcpaug",
        ]
    )
    gpu_plan = launcher.command_gpu_plan(args, launcher.plan(args))
    assert gpu_plan[("ablation", "cicdarknet", "main")] == "0"
    assert gpu_plan[("ablation", "cicdarknet", "tcpaug")] == "1"
    assert gpu_plan[("baseline", "cicdarknet", "MAML")] == "0"
    assert gpu_plan[("baseline", "cicdarknet", "ProtoNet")] == "1"
    assert gpu_plan[("ablation", "tcub", "main")] == "0"
    assert gpu_plan[("ablation", "tcub", "tcpaug")] == "1"
    assert list(gpu_plan.values()).count("0") == 8
    assert list(gpu_plan.values()).count("1") == 8


def test_auto_gpu_detection_and_six_command_distribution(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def fake_smi(command, **kwargs):
        assert command[0] == "nvidia-smi"
        return SimpleNamespace(stdout="0\n1\n")

    monkeypatch.setattr(launcher.subprocess, "run", fake_smi)
    args = launcher.parser().parse_args(["--dry-run", "--datasets", "sc"])
    assignments = launcher.command_gpu_plan(args, {})
    assert list(assignments.values()) == ["0", "1"] * 3
    args.tables = ["main"]
    assignments = launcher.command_gpu_plan(args, launcher.plan(args))
    assert list(assignments.values()).count("0") == 4
    assert list(assignments.values()).count("1") == 3


@pytest.mark.parametrize(
    "mask,expected",
    [
        ("5,2", ["5", "2"]),
        ("GPU-abc,GPU-def", ["GPU-abc", "GPU-def"]),
        ("", []),
        ("-1", []),
        ("2,-1,5", ["2"]),
    ],
)
def test_gpu_detection_respects_visibility_mask(monkeypatch, mask, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    assert launcher.detect_gpus() == expected
    args = launcher.parser().parse_args(["--dry-run"])
    if expected:
        assert launcher.gpu_pool(args) == expected
    else:
        with pytest.raises(ValueError, match="No CUDA devices detected"):
            launcher.gpu_pool(args)
        args.gpu = "-1"
        assert launcher.gpu_pool(args) == ["-1"]


def test_gpu_assignment_does_not_change_run_identity():
    args = launcher.parser().parse_args(["--datasets", "sc", "--gpu", "0"])
    run = launcher.Run("sc", 5, 32)
    first = launcher.job(args, {}, run, "test")
    args.gpu = "5"
    second = launcher.job(args, {}, run, "test")
    assert first == second
    assert "--gpus=visible" in first[2] and "--gpus=visible" in first[3]
    args.gpu = "-1"
    cpu = launcher.job(args, {}, run, "test")
    assert cpu[0] != first[0]
    assert "--require_cuda=false" in cpu[2]


def test_adaptive_query_preserves_outer_train_test_ratio():
    from hypertor.core.episode_capacity import plan_queries

    plan = plan_queries({1: 45}, [1], [1], 10, 15, 0.8, 0.25)
    assert plan["outer_train_counts"] == {"1": 36}
    assert plan["outer_test_counts"] == {"1": 9}
    assert plan["k_shot_by_class"] == {"1": 8}
    assert plan["q_query_by_class"] == {"1": 1}


def test_required_test_flows_preserves_train_capacity_in_adaptive_mode():
    from hypertor.core.episode_capacity import required_test_flows

    assert required_test_flows(10, 15, adaptive_query=True) == 2
    assert required_test_flows(10, 15, adaptive_k=True) == 2
    assert required_test_flows(10, 15, adaptive_query=False) == 25


def test_native_hypertor_plans_per_class_from_realistic_flow_counts():
    population = {0: 100, 1: 48, 2: 38, 3: 100, 4: 100, 5: 100, 6: 100, 7: 100}
    labels = list(population)
    five = plan_queries(population, labels, labels, 5, 15, 0.8, 0.25)
    ten = plan_queries(population, labels, labels, 10, 15, 0.8, 0.25)
    twenty = plan_queries(population, labels, labels, 20, 15, 0.8, 0.25)

    assert five["k_shot_by_class"] == {str(c): 5 for c in labels}
    assert five["q_query_by_class"] == {
        str(c): (3 if c == 2 else 5 if c == 1 else 15) for c in labels
    }
    assert ten["k_shot_by_class"] == {
        str(c): (9 if c == 1 else 7 if c == 2 else 10) for c in labels
    }
    assert ten["q_query_by_class"] == {
        str(c): (1 if c in (1, 2) else 10) for c in labels
    }
    assert twenty["k_shot_by_class"] == {
        str(c): (7 if c == 2 else 9 if c == 1 else 19) for c in labels
    }
    assert twenty["q_query_by_class"] == {str(c): 1 for c in labels}
    assert twenty["outer_train_counts"] == {
        "0": 80,
        "1": 38,
        "2": 30,
        "3": 80,
        "4": 80,
        "5": 80,
        "6": 80,
        "7": 80,
    }
    assert twenty["outer_test_counts"] == {
        "0": 20,
        "1": 10,
        "2": 8,
        "3": 20,
        "4": 20,
        "5": 20,
        "6": 20,
        "7": 20,
    }


def test_adaptive_kq_uses_full_train_pool_when_no_inner_validation_split():
    full = plan_from_split_counts({0: 10}, {0: 20}, 5, 10, 0.5, 0.0, adapt_k=True)
    reserved = plan_from_split_counts({0: 10}, {0: 20}, 5, 10, 0.5, 0.1, adapt_k=True)
    assert full["k_shot_by_class"] == {"0": 5}
    assert full["q_query_by_class"] == {"0": 5}
    assert reserved["k_shot_by_class"] == {"0": 4}
    assert reserved["q_query_by_class"] == {"0": 1}


def test_main_shot_subset_and_total_auxiliary_budget():
    args = launcher.parser().parse_args([
        "--datasets", "sc", "--tables", "main", "auxiliary",
        "--comparison-shots", "10", "--gpu", "0",
    ])
    cells = launcher.plan(args)
    assert {r.k for key, runs in cells.items() if key[0] == "main" for r in runs} == {10}
    run = launcher.Run("sc", 5, 32, aux=launcher.AUX[2], u=3)
    flags = launcher.base_flags(args, {}, run)
    assert "--samples_transformer=38" in flags
    assert "--unlabeled_samples_per_episode=3" in flags
    assert "--max_prob_remove_unlabeled=0.7" in flags
    assert "--push_start=10000" in flags


def test_efficiency_only_schedules_its_three_10shot_noaug_baselines():
    args = launcher.parser().parse_args(
        ["--tables", "efficiency", "--datasets", *launcher.DATASETS, "--dry-run"]
    )
    commands = list(launcher.comparison_commands(args, {}))
    assert {model for _, model, _, _ in commands} == {"ProtoNet", "MAML", "MetaRockETC"}
    assert {dataset for dataset, _, _, _ in commands} == {"sc"}
    for _, _, env, _ in commands:
        assert env["SHOTS"] == "10"
        assert env["AUGS"] == "no_aug"

    cells = launcher.plan(args)
    assert {key[0] for key in cells} == {"efficiency"}
    assert len(cells) == 2


def test_tcpaug_only_does_not_launch_baselines_or_sc_runs():
    args = launcher.parser().parse_args(
        ["--tables", "tcpaug", "--datasets", "cicdarknet", "sc", "--dry-run"]
    )
    cells = launcher.plan(args)
    assert {run.dataset for key, runs in cells.items() for run in runs} == {"cicdarknet"}
    assert list(launcher.comparison_commands(args, {})) == []
    assert launcher.comparison_models_for_tables(args) == ()


def test_comparison_split_tags_match_method_launcher_layouts():
    args = launcher.parser().parse_args(["--tables", "main", "--datasets", "sc"])
    expected_suffixes = {
        "MAML": "clean_support_query_val_mamlref_v11_hypertransformer_batch_bn_task32_steps10000_wd0_seqlen32_packet256_adaptivekq15_samples0",
        "ProtoNet": "clean_support_query_val_protonetref_v11_hypertransformer_batch_bn_e200_ep500_task1_lr0p01_wd0p0005_mom0p9_ms120_160_g0p1_seqlen32_packet256_adaptivekq15_samples0",
        "MetaRockETC": "clean_support_query_val_v8_seqlen32_packet256_adaptivekq15_samples0",
        "LEXNet": "clean_support_query_val_v8_epoch_source_adaptivekq15_samples0",
        "NetMamba": "heldout_val_v8_adaptivekq15_samples0",
            "NetMambaPlus": "sizesigned_sizes_debiaszero_ip_port_seqdarkflow_v5_flow_disjoint_support_query_val_v9_bibyte10x160_seqlen32_packet256_adaptivekq15_samples0",
    }
    for model, suffix in expected_suffixes.items():
        assert launcher.comparison_split_tag(args, model).endswith(suffix)


def test_comparison_commands_preserve_configured_mamba_python_and_checkpoint_paths(monkeypatch):
    monkeypatch.setenv("NETMAMBA_PYTHON", "/env/netmamba/bin/python")
    monkeypatch.setenv("NETMAMBAPLUS_PYTHON", "/env/netmambaplus/bin/python")
    monkeypatch.setenv("CHECKPOINT", "/models/pretrained-checkpoint.pth")
    monkeypatch.setenv("NETMAMBA_ROOT", "/models/netmamba-source")
    args = launcher.parser().parse_args(["--tables", "main", "--datasets", "sc"])
    args.python = "/env/hypertor/bin/python"
    envs = {
        model: env
        for _, model, env, _ in launcher.comparison_commands(args, {})
    }
    assert envs["NetMamba"]["NETMAMBA_PYTHON"] == "/env/netmamba/bin/python"
    assert envs["NetMambaPlus"]["NETMAMBAPLUS_PYTHON"] == "/env/netmambaplus/bin/python"
    assert envs["NetMamba"]["CHECKPOINT"] == "/models/pretrained-checkpoint.pth"
    assert envs["NetMambaPlus"]["CHECKPOINT"] == "/models/pretrained-checkpoint.pth"
    assert envs["NetMamba"]["NETMAMBA_ROOT"] == "/models/netmamba-source"
    assert envs["NetMambaPlus"]["NETMAMBA_ROOT"] == "/models/netmamba-source"


def test_model_specific_checkpoint_paths_take_precedence_over_shared_override(monkeypatch):
    monkeypatch.setenv("CHECKPOINT", "/models/shared-checkpoint.pth")
    monkeypatch.setenv("NETMAMBA_CHECKPOINT", "/models/netmamba-specific.pth")
    monkeypatch.setenv("NETMAMBA_PLUS_CHECKPOINT", "/models/netmambaplus-specific.pth")
    args = launcher.parser().parse_args(["--tables", "main", "--datasets", "sc"])
    args.python = "/env/hypertor/bin/python"
    envs = {
        model: env
        for _, model, env, _ in launcher.comparison_commands(args, {})
    }
    assert envs["NetMamba"]["CHECKPOINT"] == "/models/netmamba-specific.pth"
    assert envs["NetMambaPlus"]["CHECKPOINT"] == "/models/netmambaplus-specific.pth"


def test_quick_validation_keeps_original_training_budgets_and_existing_paths():
    import re

    script = launcher.ROOT / "scripts/quick_validate_comparisons.sh"
    source = script.read_text(encoding="utf-8")
    subprocess.run(["bash", "-n", str(script)], check=True)
    for forbidden in (
        "TRAIN_STEPS=2",
        "EPOCHS=2",
        "--train-steps 2",
        "--eval-episodes 2",
        "--ft-steps 2",
        "--source-epochs 2",
    ):
        assert forbidden not in source
    for variable in (
        "HYPERTOR_PYTHON",
        "NETMAMBA_PYTHON",
        "NETMAMBAPLUS_PYTHON",
        "CHECKPOINT",
        "NETMAMBA_CHECKPOINT",
        "NETMAMBA_PLUS_CHECKPOINT",
    ):
        assert not re.search(rf"(?m)^\s*(?:export\s+)?{variable}=", source)
    assert "Original per-method training/evaluation budgets are unchanged" in source
    assert 'RESULT_ROOT="$RESULT_ROOT/comparisons/$model"' in source


def test_main_comparison_filters_augmentations_and_unavailable_netmamba_aug():
    args = launcher.parser().parse_args(
        [
            "--tables", "main",
            "--datasets", "sc",
            "--comparison-shots", "5", "10",
            "--main-augs", "aug",
            "--comparison-models", "MAML", "NetMamba",
        ]
    )
    commands = list(launcher.comparison_commands(args, {}))
    assert [model for _, model, _, _ in commands] == ["MAML"]
    assert commands[0][2]["SHOTS"] == "5 10"
    assert commands[0][2]["AUGS"] == "aug"
    cells = launcher.plan(args)
    assert all(key[1].endswith("-SimAll") for key in cells)
    assert len(cells) == 2


def test_comparison_and_supervised_launchers_default_to_tcp_and_deduplicate():
    paths = [
        launcher.ROOT / "data" / "exps" / model / script
        for model, script in launcher.COMPARISON_LAUNCHERS.items()
    ]
    paths.append(launcher.ROOT / "data" / "exps" / "supervised" / "run_supervised_all.sh")
    for path in paths:
        source = path.read_text()
        assert ': "${INCLUDE_UDP:=0}"' in source
        assert ': "${PCAP_DEDUPLICATE:=1}"' in source


def test_min_flow_packets_is_one_shared_setting_with_lexnet_floor():
    args = launcher.parser().parse_args(["--datasets", "sc"])
    args.min_flow_packets = 5
    args.min_flow_packets_explicit = False
    assert launcher.effective_min_flow_packets(args, "MAML") == 5
    assert launcher.effective_min_flow_packets(args, "NetMamba") == 5
    assert launcher.effective_min_flow_packets(args, "LEXNet") == 16

    args.min_flow_packets = 8
    args.min_flow_packets_explicit = True
    assert launcher.effective_min_flow_packets(args, "MAML") == 8
    assert launcher.effective_min_flow_packets(args, "LEXNet") == 16


def test_supervised_commands_use_only_canonical_flow_and_byte_backends():
    args = launcher.parser().parse_args(
        ["--datasets", "sc", "--include-supervised"]
    )
    args.run_id = "20261228_174300_1234"
    args.min_flow_packets = 5
    args.min_flow_packets_explicit = False
    args.packet_limit_explicit = False
    args.seq_len_explicit = False
    environments = {
        str(method).lower(): env
        for _dataset, method, env, _command in launcher.supervised_commands(args)
    }
    assert environments["lexnet"]["MIN_FLOW_PACKETS"] == "16"
    assert environments["netmamba"]["MIN_FLOW_PACKETS"] == "5"
    assert environments["netmambaplus"]["MIN_FLOW_PACKETS"] == "5"
    assert environments["netmamba"]["PCAP_BACKEND"] == "darkflow"
    assert environments["netmambaplus"]["PCAP_BACKEND"] == "darkflow"
    assert environments["netmamba"]["BYTE_BACKEND"] == "scapy"
    assert environments["netmambaplus"]["BYTE_BACKEND"] == "scapy"
    assert "LEXNET_MIN_FLOW_PACKETS" not in environments["lexnet"]
    assert "FLOW_MODE" not in environments["netmambaplus"]
