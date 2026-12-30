from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
LEXNET_DIR = ROOT / "data" / "exps" / "LEXNet"
HYPERTOR_DIR = ROOT
for path in (str(ROOT), str(LEXNET_DIR), str(HYPERTOR_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

lexnet_tor = importlib.import_module("lexnet_tor")


def test_fewshot_source_defaults_follow_official_lexnet_epoch_schedule(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lexnet_tor.py"])
    args = lexnet_tor.parser().parse_args()

    assert args.source_epochs == 1000
    assert args.source_warm_epochs == 5
    assert args.source_push_freq == 20
    assert args.source_push_start == 10
    assert args.source_push_last_epochs == 20
    assert args.source_batch_size == 1024
    assert args.joint_lr_step_size == 100
    assert args.gamma_lr == 0.5
    assert args.max_prototypes == 0
    assert args.val_patience == 0


def test_lexnet_flow_reader_defaults_and_timeout_override(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lexnet_tor.py"])
    args = lexnet_tor.parser().parse_args()

    assert args.idle_timeout == 120.0
    assert args.active_timeout == 120
    assert isinstance(args.active_timeout, int)
    override = lexnet_tor.parser().parse_args(["--idle-timeout", "120", "--active-timeout", "3600"])
    assert (override.idle_timeout, override.active_timeout) == (120.0, 3600)
    assert args.batch_log_every == 1
    assert lexnet_tor.pc.DARKFLOW_EXPIRATION_CHECK_INTERVAL == 60


def test_batch_diagnostics_report_input_and_model_output(capsys):
    lexnet_tor.configure_batch_logging(1)
    lexnet_tor.log_batch_io(
        "unit-test",
        torch.tensor([[[[1.0, -1.0]]], [[[2.0, -2.0]]]]),
        torch.tensor([0, 1]),
        torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        loss=torch.tensor(0.25),
    )
    output = capsys.readouterr().out
    assert "[LEXNet batch]" in output
    assert '"input"' in output
    assert '"logits"' in output
    assert '"label_hist"' in output
    assert '"pred_hist"' in output


def test_fewshot_source_uses_three_independent_upstream_optimizers():
    model = lexnet_tor.build_model(2, [0, 1], torch.device("cpu"))
    args = SimpleNamespace(
        source_lr=1e-3,
        source_proto_lr=1e-1,
        source_head_lr=1e-2,
        joint_lr_step_size=100,
        gamma_lr=0.5,
    )
    warm, joint, head, scheduler = lexnet_tor.source_optimizers(model, args)

    assert [p for group in warm.param_groups for p in group["params"]] == [
        model.prototype_vectors
    ]
    joint_ids = {id(p) for group in joint.param_groups for p in group["params"]}
    assert joint_ids == {
        *(id(p) for p in model.features.parameters()),
        id(model.prototype_vectors),
    }
    assert id(model.last_layer.weight) not in joint_ids
    assert [p for group in head.param_groups for p in group["params"]] == [
        model.last_layer.weight
    ]
    assert warm.param_groups[0]["lr"] == 1e-1
    assert joint.param_groups[0]["lr"] == 1e-3
    assert joint.param_groups[0]["weight_decay"] == 1e-3
    assert joint.param_groups[1]["lr"] == 1e-1
    assert head.param_groups[0]["lr"] == 1e-2
    assert scheduler.step_size == 100
    assert scheduler.gamma == 0.5


def test_fewshot_source_epoch_visits_each_original_flow_once(monkeypatch):
    seen = []

    def fake_draw_views(base, augmented, probability, rng):
        return base

    def fake_update(model, opt, x, y):
        seen.extend(x[:, 0, 0, 0].tolist())
        return 1.0

    monkeypatch.setattr(lexnet_tor, "draw_views", fake_draw_views)
    monkeypatch.setattr(lexnet_tor, "update", fake_update)

    n = 8
    base = np.zeros((n, 1, lexnet_tor.T, 2), dtype=np.float32)
    for index in range(n):
        base[index] = index + 1
    augmented = np.empty((n, 0, 1, lexnet_tor.T, 2), dtype=np.float32)
    labels = np.arange(n, dtype=np.int64)
    args = SimpleNamespace(source_batch_size=3, aug_probability=0.0)

    loss = lexnet_tor.source_epoch(
        model=object(),
        opt=object(),
        base=base,
        augmented=augmented,
        labels=labels,
        args=args,
        device=torch.device("cpu"),
        rng=np.random.default_rng(123),
    )

    assert loss == 1.0
    assert sorted(seen) == list(range(1, n + 1))
    assert len(seen) == n


def test_fewshot_push_epochs_match_upstream_zero_based_range():
    args = SimpleNamespace(
        source_epochs=1000,
        source_push_start=10,
        source_push_freq=20,
    )
    pushes = [
        epoch for epoch in range(1, args.source_epochs + 1)
        if lexnet_tor.is_source_push_epoch(epoch, args)
    ]
    assert pushes == list(range(20, 1000, 20))
    assert 1000 not in pushes
