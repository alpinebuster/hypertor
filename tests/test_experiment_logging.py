import os
import sys
from pathlib import Path

from scripts import run_experiments as launcher


def test_background_launcher_reuses_nohup_log_without_second_tee(tmp_path, monkeypatch):
    log_path = tmp_path / "batch_20261228_174300.log"
    command_path = tmp_path / "batch_20261228_174300.command.sh"
    monkeypatch.setenv("EXPERIMENT_BATCH_LOG_FROM_NOHUP", "1")
    monkeypatch.setenv("EXPERIMENT_BATCH_LOG", str(log_path))
    monkeypatch.setenv("EXPERIMENT_BATCH_COMMAND", str(command_path))

    args = launcher.parser().parse_args(["--datasets", "sc"])
    args.log_root = tmp_path
    handle = launcher.start_batch_logging(args)
    try:
        assert handle[0] is None
        assert handle[3] == command_path
        assert command_path.exists()
    finally:
        launcher.stop_batch_logging(handle)


def test_train_and_eval_append_to_one_timestamped_log(tmp_path):
    log_path = tmp_path / "seed2026_20261228_174300.log"
    launcher.run_phase(
        "train",
        [sys.executable, "-c", "print('train-output')"],
        log_path,
        os.environ.copy(),
    )
    launcher.run_phase(
        "evaluate",
        [sys.executable, "-c", "print('eval-output')"],
        log_path,
        os.environ.copy(),
    )
    content = log_path.read_text()
    assert "TRAIN START" in content and "EVALUATE START" in content
    assert content.count("train-output") == 1
    assert content.count("eval-output") == 1


def test_shell_capture_writes_command_output_once_to_shared_log(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    helper = root / "data/exps/_experiment_logging.sh"
    log_path = tmp_path / "nohup_20261228_174300.log"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; run_logged_capture "$2" bash -c "printf unique-output"',
            "test",
            str(helper),
            str(tmp_path / "work"),
        ],
        env={
            **os.environ,
            "EXPERIMENT_BATCH_LOG": str(log_path),
            "EXPERIMENT_BATCH_LOG_FROM_NOHUP": "1",
        },
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout == ""
    assert log_path.read_text().count("unique-output") == 1


def test_shell_result_root_is_timestamped_and_logs_are_separate(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    helper = root / "data/exps/_experiment_logging.sh"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; RESULT_ROOT="$2"; ensure_timestamped_result_root; printf "%s\\n%s\\n%s" "$RUN_ID" "$RESULT_ROOT" "$LOG_ROOT"',
            "test",
            str(helper),
            str(tmp_path / "results"),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    run_id, result_root, log_root = result.stdout.splitlines()
    assert run_id in result_root
    assert result_root.endswith(f"/runs/{run_id}")
    assert log_root == f"{result_root}/_logs"
