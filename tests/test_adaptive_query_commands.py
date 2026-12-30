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
        {0: 80, 2: 30, 3: 160},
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
        args, {0: 80, 2: 30, 3: 160}, {0: 20, 2: 8, 3: 40}, val_fraction=0.25
    )
    assert args.episode_plan["requested_k_shot"] == 20
    assert args.episode_plan["requested_q_query"] == 15


def test_adaptive_episode_fails_only_when_one_support_and_query_cannot_fit():
    with pytest.raises(ValueError, match="at least 2 distinct flows"):
        plan_from_split_counts({2: 2}, {2: 1}, 20, 15, 0.8, 0.25, adapt_k=True)


def _group_root(log_root):
    (root,) = log_root.glob("*_commands")
    return root


def _planned_args(path):
    subprocess.run(["bash", "-n", str(path)], check=True)
    return [launcher.parser().parse_args(shlex.split(line)[2:])
            for line in path.read_text().splitlines()
            if "scripts/run_experiments.py" in line and not line.startswith("#")]


def test_dry_run_writes_individual_cases_per_dataset(tmp_path):
    subprocess.run([
        sys.executable, str(launcher.ROOT / "scripts/run_experiments.py"),
        "--table", "tcpaug", "--datasets", "cicdarknet", "sc", "--gpu", "1",
        "--adaptive-query", "--comparison-shots", "5", "10", "--dry-run",
        "--result-root", str(tmp_path), "--python", sys.executable,
    ], check=True, capture_output=True)
    log_root = tmp_path / "_logs"
    root = _group_root(log_root)
    cases = _planned_args(root / "cicdarknet/ours/tcpaug.sh")
    assert len(cases) == len(launcher.AUGS)
    assert {case.case for case in cases} == {f"{aug}:cicdarknet" for aug in launcher.AUGS}
    assert all(case.method == "Ours" and case.datasets == ["cicdarknet"] for case in cases)
    assert all(case.gpu == "1" and not case.dry_run and case.adaptive_query for case in cases)
    assert not (root / "sc/ours/tcpaug.sh").exists()
    (sc,) = log_root.glob("*_sc.commands.txt")
    assert "No runnable experiments" in sc.read_text()
    assert not list(root.glob("*/baselines/*.sh"))
    assert not (tmp_path / "runs").exists()
    assert "nohup" not in (root / "cicdarknet/ours/tcpaug.sh").read_text()


@pytest.mark.parametrize("auto", [False, True])
def test_dry_run_gpu_pool_distribution(tmp_path, monkeypatch, auto):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5" if auto else "0,1")
    devices = ("2", "5") if auto else ("0", "1")
    subprocess.run(
        [
            sys.executable,
            str(launcher.ROOT / "scripts/run_experiments.py"),
            "--dry-run",
            *([] if auto else ["--gpus", *devices]),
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
    root = _group_root(tmp_path / "_logs")
    groups = sorted(root.glob("sc/*/*.sh"))
    assert len(groups) == 1 + len(launcher.COMPARISON_LAUNCHERS)
    parsed = [_planned_args(group) for group in groups]
    assert all(group and len({case.gpu for case in group}) == 1 for group in parsed)
    gpu_counts = {gpu: sum(group[0].gpu == gpu for group in parsed) for gpu in devices}
    assert gpu_counts == {devices[0]: 4, devices[1]: 3}
    ours = _planned_args(root / "sc/ours/main.sh")
    assert len(ours) == 4
    assert all(case.method == "Ours" and case.tables == ["main"] for case in ours)
    plus = _planned_args(root / "sc/baselines/NetMambaPlus.sh")
    assert [case.comparison_shots for case in plus] == [[5], [10]]
    assert all(case.main_augs == ["no_aug", "aug"] and case.python == "/poetry/env/bin/python" for case in plus)
    net = _planned_args(root / "sc/baselines/NetMamba.sh")
    assert all(case.main_augs == ["no_aug"] for case in net)
    for gpu in devices:
        queue = root / f"gpu_{gpu}.sh"
        subprocess.run(["bash", "-n", str(queue)], check=True)
        assert sum(line.startswith("bash ") for line in queue.read_text().splitlines()) == gpu_counts[gpu]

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
        "idle30p0_active120_udp0_dedup1_clean_support_query_val_mamlref_v12_hypertransformer_batch_bn_task32_steps10000_wd0_"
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


def test_dry_run_splits_every_table_and_preserves_exact_run_identity(tmp_path):
    argv = ["--tables", *launcher.TABLES, "--datasets", *launcher.DATASETS,
            "--gpu", "1", "--q", "15", "--adaptive-query", "--seed", "2026",
            "--result-root", str(tmp_path), "--python", sys.executable, "--dryrun"]
    subprocess.run([sys.executable, str(launcher.ROOT / "scripts/run_experiments.py"), *argv],
                   check=True, capture_output=True)
    log_root = tmp_path / "_logs"
    root = _group_root(log_root)
    (matrix_path,) = log_root.glob("*.experiment_matrix.json")
    matrix = json.loads(matrix_path.read_text())
    records = matrix["records"]
    output = Path(matrix["protocol"]["result_root"])
    reports = set()
    actual = set()
    version = launcher.code_hash()
    for group in root.glob("*/*/*.sh"):
        for args in _planned_args(group):
            assert args.output_dir == output
            assert args.report_root not in reports
            reports.add(args.report_root)
            assert args.gpu == "1" and args.q == 15 and args.adaptive_query
            assert not args.dry_run and args.seeds == [2026]
            args.result_root = args.output_dir
            if args.method == "Ours":
                cells = launcher.plan(args)
                assert len(cells) == 1
                for (table, row, col), runs in cells.items():
                    for run in runs:
                        out = launcher.job(args, {}, run, version)[0]
                        actual.add(("hypertor", run.dataset, table, row, col, run.seed, str(out), str(group)))
            else:
                assert not launcher.plan(args)
                for dataset, model, env, _ in launcher.comparison_commands(args, {}):
                    for shot in map(int, env["SHOTS"].split()):
                        for aug in env["AUGS"].split():
                            for seed in map(int, env["SEEDS"].split()):
                                out = launcher.comparison_result_dir(args, model, dataset, shot, aug, seed)
                                actual.add(("baseline", dataset, model, shot, aug, seed, str(out), str(group)))
    expected = set()
    for record in records:
        if record["status"] != "scheduled":
            continue
        if record["kind"] == "hypertor":
            expected.add(("hypertor", record["dataset"], record["table"], record["row"], record["column"], record["seed"], record["run_dir"], record["command_file"]))
        else:
            expected.add(("baseline", record["dataset"], record["model"], record["k"], record["aug"], record["seed"], record["run_dir"], record["command_file"]))
    assert actual == expected
    assert not (tmp_path / "runs").exists()
    (collect,) = _planned_args(root / "collect.sh")
    assert collect.collect_only and collect.output_dir == output
    assert collect.tables == list(launcher.TABLES)


@pytest.mark.parametrize("method", ["lexnet", "netmamba", "netmambaplus"])
def test_direct_method_runs_only_selected_baseline(tmp_path, monkeypatch, method):
    calls = []
    monkeypatch.setattr(launcher, "execute", lambda *a: pytest.fail("unexpected HyperTor training"))
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kw: calls.append((command, kw)))
    output = tmp_path / "explicit output"
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--method", method, "--dataset", "sc",
                                     "--shot", "5", "--aug", "no_aug", "--seed", "2026",
                                     "--gpu", "0", "--python", sys.executable,
                                     "--model-python", "/model/env/bin/python", "--val-fraction", "0.2",
                                     "--output-dir", str(output)])
    launcher.main()
    assert len(calls) == 1
    command, kwargs = calls[0]
    model = launcher.method_name(method)
    env = kwargs["env"]
    assert command[:2] == ["bash", str(launcher.ROOT / "data/exps" / model / launcher.COMPARISON_LAUNCHERS[model])]
    assert env["RESULT_ROOT"] == str(output / "comparisons" / model)
    assert env["EXPERIMENT_RESULT_ROOT_EXACT"] == "1"
    assert env["VAL_FRACTION"] == "0.2"
    assert env["SHOTS"] == "5" and env["DATASETS"] == "sc" and env["SEEDS"] == "2026"
    assert env["AUGS"] == "no_aug"
    key = "NETMAMBAPLUS_PYTHON" if model == "NetMambaPlus" else "PYTHON"
    assert env[key] == "/model/env/bin/python"
    assert (output / "main.tex").is_file() and (output / "results.csv").is_file()


def test_dry_run_single_method_preserves_overrides_and_exact_collection(tmp_path):
    output = tmp_path / "a directory with spaces"
    subprocess.run([sys.executable, str(launcher.ROOT / "scripts/run_experiments.py"),
                    "--method", "netmamba+", "--dataset", "sc", "--shot", "10", "--aug", "aug",
                    "--seed", "2027", "--gpu", "0", "--python", sys.executable,
                    "--model-python", "/env/custom/bin/python", "--data-pcap-dir", str(tmp_path / "pcaps"),
                    "--output-dir", str(output), "--dryrun"], check=True, capture_output=True)
    root = _group_root(output / "_logs")
    (group,) = root.glob("sc/baselines/*.sh")
    (case,) = _planned_args(group)
    assert case.method == "NetMambaPlus" and case.tables == ["main"]
    assert case.output_dir == output and case.model_python == "/env/custom/bin/python"
    assert case.data_pcap_dir == tmp_path / "pcaps"
    assert case.comparison_shots == [10] and case.main_augs == ["aug"]
    (matrix_path,) = (output / "_logs").glob("*.experiment_matrix.json")
    (record,) = json.loads(matrix_path.read_text())["records"]
    assert record["model"] == "NetMambaPlus" and record["command_file"] == str(group)
    assert not (output / "comparisons").exists()
    subprocess.run(["bash", str(root / "collect.sh")], check=True, capture_output=True)
    assert (output / "main.tex").is_file()



def test_dry_run_efficiency_reuses_main_noaug_and_cpu_disables_mamba(tmp_path):
    subprocess.run([sys.executable, str(launcher.ROOT / "scripts/run_experiments.py"),
                    "--datasets", "sc", "--tables", "main", "efficiency", "--shot", "5", "10",
                    "--aug", "aug", "--seed", "2026", "--gpu", "-1", "--dry-run",
                    "--python", sys.executable, "--output-dir", str(tmp_path)], check=True, capture_output=True)
    root = _group_root(tmp_path / "_logs")
    cases = _planned_args(root / "sc/baselines/MAML.sh")
    assert cases[0].tables == ["main"] and cases[0].main_augs == ["aug"]
    assert cases[1].tables == ["main", "efficiency"] and cases[1].main_augs == ["aug"]
    assert launcher.comparison_specs_for_model(cases[1], "MAML", "sc") == ((10, "aug"), (10, "no_aug"))
    assert not (root / "sc/baselines/NetMambaPlus.sh").exists()
    (matrix_path,) = (tmp_path / "_logs").glob("*.experiment_matrix.json")
    records = json.loads(matrix_path.read_text())["records"]
    assert all(r["status"] == "disabled" and not r["command_file"] for r in records if r["model"] == "NetMambaPlus")
    reuse = [r for r in records if r["model"] == "MAML" and r["k"] == 10 and r["aug"] == "no_aug"]
    assert len(reuse) == 1 and reuse[0]["reuse_efficiency"]


def test_direct_all_dispatches_ours_and_baselines(tmp_path, monkeypatch):
    runs, calls = [], []
    monkeypatch.setattr(launcher, "execute", lambda args, cfg, run, spec: runs.append(run))
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kw: calls.append((command, kw)))
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--method", "all", "--dataset", "sc", "--table", "main",
                                     "--shot", "5", "--aug", "no_aug", "--seed", "2026", "--gpu", "0",
                                     "--comparison-models", "MAML", "LEXNet", "--python", sys.executable,
                                     "--output-dir", str(tmp_path)])
    launcher.main()
    assert len(runs) == 1 and runs[0].dataset == "sc" and runs[0].k == 5
    assert len(calls) == 2
    assert {Path(cmd[1]).parent.name for cmd, _ in calls} == {"MAML", "LEXNet"}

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


def test_experiment_pcap_backend_forwarded_and_isolated():
    args = launcher.parser().parse_args([
        "--datasets", "sc", "--dry-run", "--pcap-backend", "darkflow",
        "--idle-timeout", "45", "--active-timeout", "240", "--min-flow-packets", "8",
    ])
    run = launcher.Run("sc", 5, 32)
    _, _, train, evaluate = launcher.job(args, {}, run, "test")
    for command in (train, evaluate):
        assert "--pcap_backend=darkflow" in command
        assert "--pcap_idle_timeout=45.0" in command
        assert "--pcap_active_timeout=240" in command
        assert not any(flag.startswith("--pcap_flow_mode") for flag in command)
    for _, model, env, _ in launcher.comparison_commands(args, {}):
        assert env["PCAP_BACKEND"] == "darkflow"
        if model in {"NetMamba", "NetMambaPlus"}:
            assert env["BYTE_BACKEND"] == "darkflow"
        expected = ("45.0", "240")
        assert (env["IDLE_TIMEOUT"], env["ACTIVE_TIMEOUT"]) == expected
        assert env["MIN_FLOW_PACKETS"] == "8"
        assert "_backenddarkflow_flowdarkflow_" in launcher.comparison_split_tag(args, model)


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
        if "--output-dir" in job:
            actual_output = Path(job[job.index("--output-dir") + 1])
            aug = "aug" if "--tcp-aug" in job else "no_aug"
            assert actual_output == launcher.comparison_result_dir(args, model, "sc", 5, aug, 2026)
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
    assert "NETMAMBA_PYTHON" not in envs["NetMambaPlus"]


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
    with pytest.raises(ValueError, match="capacity=1"):
        plan_from_split_counts({0: 10}, {0: 20}, 5, 10, 0.5, 0.1, adapt_k=True)
    reserved = plan_from_split_counts({0: 10}, {0: 20}, 5, 10, 0.5, 0.2, adapt_k=True)
    assert full["k_shot_by_class"] == {"0": 5}
    assert full["q_query_by_class"] == {"0": 5}
    assert reserved["k_shot_by_class"] == {"0": 1}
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
        "MAML": "clean_support_query_val_mamlref_v12_hypertransformer_batch_bn_task32_steps10000_wd0_seqlen32_packet256_adaptivekq15_samples0",
        "ProtoNet": "clean_support_query_val_protonetref_v12_hypertransformer_batch_bn_e200_ep500_task1_lr0p01_wd0p0005_mom0p9_ms120_160_g0p1_seqlen32_packet256_adaptivekq15_samples0",
        "MetaRockETC": "clean_support_query_val_v9_seqlen32_packet256_adaptivekq15_samples0",
        "LEXNet": "clean_support_query_val_v9_nominal_epoch_source_adaptivekq15_samples0",
        "NetMamba": "heldout_val_v10_nominal_adaptivekq15_samples0",
        "NetMambaPlus": "sizesigned_sizes_debiaszero_ip_port_seqdarkflow_v5_flow_disjoint_support_query_val_v10_nominal_bibyte10x160_seqlen32_packet256_adaptivekq15_samples0",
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
    assert envs["NetMambaPlus"]["NETMAMBAPLUS_ROOT"] == str(launcher.ROOT / "data/exps/NetMambaPlus")
    assert "NETMAMBA_ROOT" not in envs["NetMambaPlus"]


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


def test_comparison_launchers_default_to_tcp_and_deduplicate():
    paths = [
        launcher.ROOT / "data" / "exps" / model / script
        for model, script in launcher.COMPARISON_LAUNCHERS.items()
    ]
    for path in paths:
        source = path.read_text()
        assert ': "${INCLUDE_UDP:=0}"' in source
        assert ': "${PCAP_DEDUPLICATE:=1}"' in source


def test_min_flow_packets_is_one_shared_setting():
    args = launcher.parser().parse_args(["--datasets", "sc"])
    args.min_flow_packets = 5
    args.min_flow_packets_explicit = False
    assert launcher.effective_min_flow_packets(args, "MAML") == 5
    assert launcher.effective_min_flow_packets(args, "NetMamba") == 5
    assert launcher.effective_min_flow_packets(args, "LEXNet") == 5

    args.min_flow_packets = 8
    args.min_flow_packets_explicit = True
    assert launcher.effective_min_flow_packets(args, "MAML") == 8
    assert launcher.effective_min_flow_packets(args, "LEXNet") == 8
