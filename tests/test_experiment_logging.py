import os
import sys
from pathlib import Path

from scripts import run_experiments as launcher


def test_background_launcher_reuses_nohup_log_without_second_tee(tmp_path, monkeypatch):
    log_path = tmp_path / "batch_20261228_174300.log"
    command_path = tmp_path / "batch_20261228_174300.commands.sh"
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
        assert not list(tmp_path.glob("*.log"))
    finally:
        launcher.stop_batch_logging(handle)


def test_train_and_eval_append_to_combined_run_log(tmp_path):
    log_dir = tmp_path / "seed2026_20261228_174300"
    log_dir.mkdir()
    launcher.run_phase(
        "train",
        [sys.executable, "-c", "print('train-output')"],
        log_dir,
        os.environ.copy(),
    )
    launcher.run_phase(
        "evaluate",
        [sys.executable, "-c", "print('eval-output')"],
        log_dir,
        os.environ.copy(),
    )
    content = (log_dir / "run.log").read_text()
    assert "TRAIN START" in content and "EVALUATE START" in content
    assert content.splitlines().count("train-output") == 1
    assert content.splitlines().count("eval-output") == 1
    canonical = (log_dir / "experiment.log").read_text()
    assert canonical == content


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
    assert result.stdout == "unique-output"
    assert log_path.read_text().count("unique-output") == 1


def test_shell_result_root_is_timestamped_only_once(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    helper = root / "data/exps/_experiment_logging.sh"
    result = subprocess.run(
        [
            "bash", "-c",
            'source "$1"; RESULT_ROOT="$2"; RUN_ID=fixed; '
            'ensure_timestamped_result_root; printf "%s\\n" "$RESULT_ROOT"; '
            'ensure_timestamped_result_root; printf "%s\\n" "$RESULT_ROOT"',
            "test", str(helper), str(tmp_path / "results"),
        ],
        text=True, capture_output=True, check=True,
    )
    expected = str(tmp_path / "results/runs/fixed")
    assert result.stdout.splitlines() == [expected, expected]


def test_run_logged_records_a_replayable_command_without_a_duplicate_log(tmp_path):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "data/exps/_experiment_logging.sh"
    output_dir = tmp_path / "run"
    completed = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{script}"; run_logged "{output_dir}" bash -c "echo python-owned-log"',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "python-owned-log" in completed.stdout
    command_file = output_dir / "commands.sh"
    assert command_file.exists()
    assert "bash -c" in command_file.read_text()
    assert not (output_dir / "run.log").exists()


def test_python_experiment_logger_captures_both_streams(tmp_path):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    log_path = tmp_path / "experiment.log"
    code = (
        "from hypertor.core.experiment_logging import configure_experiment_logging; "
        f"configure_experiment_logging(r'{log_path}', method='test', dataset='cicdarknet'); "
        "print('stdout-marker'); "
        "print('stderr-marker', file=__import__('sys').stderr)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True)
    content = log_path.read_text(encoding="utf-8")
    assert "stdout-marker" in content
    assert "stderr-marker" in content
    assert "[EXPERIMENT START]" in content


def test_shell_launcher_does_not_create_batch_log_by_default(tmp_path):
    import subprocess

    helper = Path(__file__).resolve().parents[1] / "data/exps/_experiment_logging.sh"
    completed = subprocess.run(
        [
            "bash",
            "-c",
            f'cd "{tmp_path}"; source "{helper}"; init_experiment_logging run.sh --dataset cicdarknet; printf "LOG=%s\\nCOMMAND=%s\\n" "$BATCH_LOG" "$BATCH_COMMAND"',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "LOG=" in completed.stdout
    assert "disabled (Python experiment logs only)" in completed.stdout
    assert list((tmp_path / "results/_logs").glob("*.commands.sh"))
    assert not list((tmp_path / "results/_logs").glob("*.log"))
