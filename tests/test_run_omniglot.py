import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_omniglot.py"
SPEC = importlib.util.spec_from_file_location("run_omniglot", SCRIPT)
run_omniglot = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(run_omniglot)


def test_default_omniglot_run_is_full_five_shot(monkeypatch):
    monkeypatch.delenv("OMNIGLOT_MODE", raising=False)
    args = run_omniglot.parse_args([])
    settings = run_omniglot._resolve_run_settings(args)
    assert args.mode == "full"
    assert settings["train_steps"] == 4_000_000
    assert settings["save_every"] == 50_000
    assert settings["eval_tasks"] == 1024
    assert settings["eval_batches"] == 16
    train_command, eval_command, counts = run_omniglot._build_commands(
        args, settings, Path("/tmp/run"), Path("/tmp/omniglot")
    )

    assert args.shot == 5
    assert counts["samples_transformer"] == 100
    assert counts["samples_cnn"] == 100
    assert "--samples_transformer=100" in train_command
    assert "--samples_cnn=100" in train_command
    assert "--eval_batch_size=100" in eval_command
    assert settings["eval_batch_size"] == 100


def test_one_shot_can_be_selected_explicitly():
    args = run_omniglot.parse_args(["--shot", "1"])
    settings = run_omniglot._resolve_run_settings(args)
    _, _, counts = run_omniglot._build_commands(
        args, settings, Path("/tmp/run"), Path("/tmp/omniglot")
    )

    assert args.shot == 1
    assert counts["samples_transformer"] == 20
    assert counts["samples_cnn"] == 60


def test_smoke_mode_is_explicit():
    args = run_omniglot.parse_args(["smoke"])
    settings = run_omniglot._resolve_run_settings(args)
    assert args.mode == "smoke"
    assert settings["train_steps"] == 2
    assert settings["save_every"] == 1
