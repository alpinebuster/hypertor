"""Adaptive Q counts and runnable command plans (no real PCAP or GPU)."""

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
    assert plan == args.episode_plan
    assert args.q_query == 4 and args.k_shot == 5
    assert query_metadata(args)["requested_q_query"] == 15


def test_flow_views_do_not_expand_capacity_and_partition_remains_disjoint():
    train_ids = np.array([f"flow-{i}" for i in range(36)])
    ids = np.concatenate([train_ids, train_ids])
    data = np.arange(len(ids))[:, None]
    args = SimpleNamespace(
        adaptive_query=True, k_shot=5, q_query=15, train_fraction=0.8
    )
    apply_adaptive_query(args, {1: len(np.unique(ids))}, {1: 9}, val_fraction=0.25)
    _, fit_groups, _, _, _, val_groups = partition_training(
        {1: data},
        {1: ids},
        [1],
        0.25,
        2026,
        args.k_shot + args.q_query,
    )
    assert len(set(fit_groups[1])) == 27 and len(set(val_groups[1])) == 9
    assert not set(fit_groups[1]) & set(val_groups[1])


@pytest.mark.parametrize("val_fraction", [0, 0.25])
def test_keep_q_if_possible_and_never_reduce_k(val_fraction):
    assert (
        plan_from_split_counts({0: 160}, {0: 40}, 5, 15, 0.8, val_fraction)[
            "effective_q_query"
        ]
        == 15
    )
    with pytest.raises(ValueError, match="10-shot needs at least 11"):
        plan_from_split_counts({0: 36}, {0: 9}, 10, 15, 0.8, val_fraction)


def test_dry_run_command_file(tmp_path):
    subprocess.run(
        [
            sys.executable,
            str(launcher.ROOT / "scripts/run_experiments.py"),
            "--tables",
            "tcpaug",
            "--datasets",
            "cicdarknet",
            "sc",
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
    (path,) = (tmp_path / "_logs").glob("*.commands.txt")
    subprocess.run(["bash", "-n", str(path)], check=True)
    lines = path.read_text().splitlines()
    commands = [
        shlex.split(line)
        for line in lines
        if line and not line.startswith("#") and " bash " in f" {line} "
    ]
    assert len(commands) == len(launcher.COMPARISON_LAUNCHERS)
    assert len([line for line in lines if line.startswith("# TRAIN:")]) == 0
    assert len([line for line in lines if line.startswith("# EVALUATE:")]) == 0
    command_lines = [
        line
        for line in lines
        if line and not line.startswith("#") and " bash " in f" {line} "
    ]
    assert all(
        "ADAPTIVE_QUERY=1" in line
        and "SAMPLES_PER_LABEL=100" in line
        and "SHOTS='5 10'" in line
        and "CUDA_VISIBLE_DEVICES=1" in line
        for line in command_lines
    )
    for model, script in launcher.COMPARISON_LAUNCHERS.items():
        assert (
            sum(
                any(arg.endswith(f"/{model}/{script}") for arg in cmd)
                for cmd in commands
            )
            == 1
        )
    assert not (tmp_path / "runs").exists()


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
            assert job[job.index("--samples-per-label") + 1] == "100"
            assert "--recursive" in job
    if model == "NetMambaPlus":
        preparations = [call for call in calls if "--print-cache-path" in call]
        assert len(preparations) == 2
        assert all(
            "--k-shot" in call
            and "--adaptive-query" in call
            and "--recursive" in call
            and call[call.index("--samples-per-label") + 1] == "100"
            for call in preparations
        )


def test_adaptive_query_plan_minimally_rebalances_outer_test():
    from hypertor.core.episode_capacity import plan_queries

    plan = plan_queries({1: 45}, [1], [1], 10, 15, 0.8, 0.25)
    assert plan["outer_train_counts"] == {"1": 34}
    assert plan["outer_test_counts"] == {"1": 11}
    assert plan["effective_q_query"] == 1


def test_required_test_flows_respects_adaptive_and_fixed_query_modes():
    from hypertor.core.episode_capacity import required_test_flows

    assert required_test_flows(10, 15, adaptive_query=True) == 11
    assert required_test_flows(10, 15, adaptive_query=False) == 25
