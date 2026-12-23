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
        assert f"DATASETS={dataset}" in "\n".join(lines)
        assert f"--datasets {dataset}" in "\n".join(lines)

        launch_lines = [
            line
            for line in lines
            if line.startswith("nohup ") and line.rstrip().endswith("&")
        ]
        # One ablation launcher plus all six comparison models.
        assert len(launch_lines) == 1 + len(launcher.COMPARISON_LAUNCHERS)
        assert all(
            ' > "$LOG_DIR/' in line and " 2>&1 &" in line for line in launch_lines
        )
        ablation_lines = [
            line for line in launch_lines if "scripts/run_experiments.py" in line
        ]
        assert len(ablation_lines) == 1
        assert "--gpu 1" in ablation_lines[0]
        assert "--adaptive-query" in ablation_lines[0]
        comparison_lines = [line for line in launch_lines if "bash " in line]
        assert len(comparison_lines) == len(launcher.COMPARISON_LAUNCHERS)
        assert all("ADAPTIVE_QUERY=1" in line for line in comparison_lines)
        assert all("SAMPLES_PER_LABEL=0" in line for line in comparison_lines)
        assert all("CUDA_VISIBLE_DEVICES=1" in line for line in comparison_lines)
        assert all(f"DATASETS={dataset}" in line for line in comparison_lines)
        assert all("SHOTS=5 10" in line for line in comparison_lines)
        assert all("--dry-run" not in line for line in launch_lines)
        for model, script in launcher.COMPARISON_LAUNCHERS.items():
            assert sum(f"/{model}/{script}" in line for line in comparison_lines) == 1
        assert str(command_file) in manifest_text

    assert not (tmp_path / "runs").exists()


def test_experiment_launcher_defaults_to_all_eligible_and_adaptive_kq():
    args = launcher.parser().parse_args(["--datasets", "sc", "--dry-run"])
    assert args.samples_per_label == 0
    assert args.adaptive_query is True
    assert args.train_fraction == 0.8
    assert args.val_fraction == 0.25
    fixed = launcher.parser().parse_args(
        ["--datasets", "sc", "--dry-run", "--no-adaptive-query"]
    )
    assert fixed.adaptive_query is False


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
        assert ': "${ADAPTIVE_QUERY:=1}"' in source
        assert "adaptive_args+=(--adaptive-query)" in source
        assert "adaptive_args+=(--no-adaptive-query)" in source
        assert ': "${RECURSIVE:=1}"' in source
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
        assert "--adaptive-query" in job
        assert job[job.index("--q-query") + 1] == "15"
        assert job[job.index("--k-shot") + 1] == "5"
        if model != "NetMambaPlus":
            assert job[job.index("--samples-per-label") + 1] == "0"
            assert "--recursive" in job
    if model == "NetMambaPlus":
        preparations = [call for call in calls if "--print-cache-path" in call]
        assert len(preparations) == 2
        assert all(
            "--k-shot" in call
            and "--adaptive-query" in call
            and "--recursive" in call
            and call[call.index("--samples-per-label") + 1] == "0"
            for call in preparations
        )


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
