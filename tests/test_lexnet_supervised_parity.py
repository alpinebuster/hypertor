from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
SUPERVISED_DIR = ROOT / "data" / "exps" / "supervised"
LEXNET_DIR = ROOT / "data" / "exps" / "LEXNet"
for path in (str(ROOT), str(LEXNET_DIR), str(SUPERVISED_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

supervised = importlib.import_module("lexnet_supervised")
lexnet_tor = importlib.import_module("lexnet_tor")


class TinyLexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.BatchNorm1d(2),
            nn.Linear(2, 4),
            nn.ReLU(),
        )
        self.prototype_vectors = nn.Parameter(torch.ones(2))
        self.last_layer = nn.Linear(4, 2, bias=False)


def _args():
    return SimpleNamespace(
        source_lr=1e-3,
        source_proto_lr=1e-1,
        source_head_lr=1e-2,
        joint_lr_step_size=100,
        gamma_lr=0.5,
    )




def test_supervised_cli_defaults_match_official_lexnet_config(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lexnet_supervised.py",
            "--lexnet-root", "/tmp/LEXNet",
            "--lexnet-adapter-root", "/tmp/adapter",
            "--hypertor-root", "/tmp/HyperTor",
            "--data-pcap-dir", "/tmp/pcaps",
            "--cache-dir", "/tmp/cache",
            "--dataset", "sc",
            "--output-dir", "/tmp/out",
        ],
    )
    args = supervised.parse_args()
    assert args.seqlen == 20
    assert args.packet_limit is None
    assert args.drop_seq_len == 16
    assert args.include_udp is False
    assert args.epochs == 1000
    assert args.warm_epochs == 5
    assert args.push_freq == 20
    assert args.push_start == 10
    assert args.push_last_epochs == 20
    assert args.batch_size == 1024
    assert args.source_lr == 1e-3
    assert args.source_proto_lr == 1e-1
    assert args.source_head_lr == 1e-2
    assert args.joint_lr_step_size == 100
    assert args.gamma_lr == 0.5
    assert args.max_prototypes == 0


def test_lexnet_uses_three_independent_upstream_optimizers():
    model = TinyLexNet()
    warm, joint, head, scheduler = supervised.make_optimizers(model, _args())

    assert [p for group in warm.param_groups for p in group["params"]] == [
        model.prototype_vectors
    ]
    joint_ids = {
        id(p) for group in joint.param_groups for p in group["params"]
    }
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


def test_frozen_lexnet_backbone_keeps_batchnorm_in_training_mode():
    model = TinyLexNet()
    warm, _, _, _ = supervised.make_optimizers(model, _args())
    supervised.set_training_stage(model, "warm")

    assert model.training
    assert model.features.training
    assert all(not p.requires_grad for p in model.features.parameters())
    assert model.prototype_vectors.requires_grad
    assert not model.last_layer.weight.requires_grad

    before = model.features[0].running_mean.clone()
    x = torch.randn(8, 2) + 4.0
    y = torch.tensor([0, 1] * 4)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    def loss_fn(net, batch, labels):
        logits = net.last_layer(net.features(batch))
        return nn.functional.cross_entropy(logits, labels) + 0.0 * net.prototype_vectors.sum()

    supervised.train_epoch(model, loader, warm, torch.device("cpu"), loss_fn)
    assert model.features[0].training
    assert not torch.equal(before, model.features[0].running_mean)


def test_lexnet_stage_policy_matches_warm_joint_and_push_modes():
    model = TinyLexNet()

    supervised.set_training_stage(model, "warm")
    assert model.training and model.features.training
    assert not any(p.requires_grad for p in model.features.parameters())
    assert model.prototype_vectors.requires_grad
    assert not model.last_layer.weight.requires_grad

    supervised.set_training_stage(model, "joint")
    assert model.training and model.features.training
    assert all(p.requires_grad for p in model.features.parameters())
    assert model.prototype_vectors.requires_grad
    assert not model.last_layer.weight.requires_grad

    supervised.set_training_stage(model, "head")
    assert model.training and model.features.training
    assert not any(p.requires_grad for p in model.features.parameters())
    assert not model.prototype_vectors.requires_grad
    assert model.last_layer.weight.requires_grad


def test_adapter_stage_does_not_freeze_batchnorm_running_statistics():
    model = TinyLexNet()
    lexnet_tor.stage(model, "warm")
    assert model.training
    assert model.features.training
    lexnet_tor.stage(model, "head")
    assert model.training
    assert model.features.training




def test_lexnet_growth_distances_average_each_class_over_all_samples():
    distances = torch.tensor(
        [
            [[[1.0]], [[100.0]]],
            [[[9.0]], [[2.0]]],
        ]
    )
    # One prototype per class. The upstream growth statistic averages
    # distances from every sample to each class prototype: [5.0, 51.0].
    per_sample = lexnet_tor.classwise_min_distances_all_samples(
        distances, owners=[0, 1], n_classes=2
    )
    torch.testing.assert_close(per_sample.mean(dim=0), torch.tensor([5.0, 51.0]))


def test_lexnet_growth_uses_official_epoch_percentiles_and_cutoff(monkeypatch):
    monkeypatch.setattr(lexnet_tor, "kurtosis", lambda values: 1.0)
    means = np.asarray([1, 2, 3, 4, 5, 6, 7, 8, 9, 100], dtype=np.float64)
    owners = list(range(10))

    assert lexnet_tor.growth_candidates(means, owners, epoch_number=20) == [7, 8, 9]
    assert lexnet_tor.growth_candidates(means, owners, epoch_number=60) == [9]
    assert lexnet_tor.growth_candidates(means, owners, epoch_number=100) == []


def test_lexnet_signed_size_adapter_does_not_clip_packet_lengths(monkeypatch):
    monkeypatch.setattr(
        lexnet_tor.pc,
        "select_feature_axis",
        lambda raw, names, axis=0: np.asarray(raw),
    )
    raw = np.asarray(
        [
            [1.0, -1.0, 1.0],
            [1800.0, 2000.0, 1500.0],
        ],
        dtype=np.float32,
    )
    signed = lexnet_tor.signed_sizes(raw)
    np.testing.assert_array_equal(signed[:3], [1800.0, -2000.0, 1500.0])


def test_lexnet_sequence_length_is_configurable_from_16_to_1024(monkeypatch):
    monkeypatch.setattr(
        lexnet_tor.pc,
        "select_feature_axis",
        lambda raw, names, axis=0: np.asarray(raw),
    )
    raw = np.vstack([
        np.ones(1024, dtype=np.float32),
        np.arange(1, 1025, dtype=np.float32),
    ])
    original = lexnet_tor.T
    try:
        assert lexnet_tor.configure_sequence_length(16) == 16
        assert lexnet_tor.signed_sizes(raw).shape == (16,)
        model = lexnet_tor.build_model(2, [0, 1], torch.device("cpu")).eval()
        with torch.no_grad():
            logits, _ = model(torch.zeros(2, 1, 16, 2))
        assert logits.shape == (2, 2)

        assert lexnet_tor.configure_sequence_length(1024) == 1024
        assert lexnet_tor.signed_sizes(raw).shape == (1024,)
        model = lexnet_tor.build_model(2, [0, 1], torch.device("cpu")).eval()
        with torch.no_grad():
            logits, _ = model(torch.zeros(2, 1, 1024, 2))
        assert logits.shape == (2, 2)

        with pytest.raises(ValueError, match="16 and 1024"):
            lexnet_tor.configure_sequence_length(15)
        with pytest.raises(ValueError, match="16 and 1024"):
            lexnet_tor.configure_sequence_length(1025)
    finally:
        lexnet_tor.configure_sequence_length(original)


def test_lexnet_fewshot_cli_accepts_seqlen_and_min_flow_packets():
    args = lexnet_tor.parser().parse_args([
        "--seqlen", "1024", "--packet-limit", "1024",
        "--min-flow-packets", "16",
    ])
    assert args.seqlen == 1024
    assert args.packet_limit == 1024
    assert args.drop_seq_len == 16


def test_lexnet_preprocessing_matches_official_abs_sign_minmax_layout():
    from sklearn.preprocessing import MinMaxScaler

    x_train = np.asarray(
        [[-100.0, 200.0, -300.0], [400.0, -500.0, 600.0]],
        dtype=np.float32,
    )
    scalers = (MinMaxScaler().fit(np.abs(x_train)), MinMaxScaler().fit(np.sign(x_train)))
    actual = lexnet_tor.transform(x_train, scalers)

    x1 = scalers[0].transform(np.abs(x_train))
    x2 = scalers[1].transform(np.sign(x_train))
    expected = np.concatenate([x1, x2], axis=1).reshape(
        (x_train.shape[0], 1, x_train.shape[1], 2), order="F"
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)




def test_lexnet_objective_matches_official_cluster_separation_and_l2_terms():
    model = lexnet_tor.build_model(2, [0, 1], torch.device("cpu"))
    x = torch.rand(3, 1, 20, 2)
    y = torch.tensor([0, 1, 0], dtype=torch.long)
    logits, distances = model(x)

    identity = model.prototype_class_identity.to(y.device)
    mask = identity[..., y].T
    max_dist = int(np.prod(model.prototype_shape[1:]))
    cluster = (max_dist - ((max_dist - distances) * mask).max(1).values).mean()
    wrong = 1 - mask
    separation = (
        max_dist - ((max_dist - distances) * wrong).max(1).values
    ).mean()
    reg_prototypes = model.prototype_vectors.norm(p=2)
    reg_last = (
        model.last_layer.weight * (1 - identity.T)
    ).norm(p=2)
    expected = (
        torch.nn.functional.cross_entropy(logits, y)
        + 0.8 * cluster
        - 0.08 * separation
        + 1e-3 * reg_prototypes
        + 1e-4 * reg_last
    )
    actual = lexnet_tor.loss_fn(model, x, y)
    torch.testing.assert_close(actual, expected)


def test_original_lexnet_backbone_and_prototype_input_shape():
    from models.lexnet_backbone import lexnet_backbone

    backbone = lexnet_backbone(baseline_activation_function="sigmoid").eval()
    with torch.no_grad():
        features = backbone(torch.randn(2, 1, 20, 2))
    assert tuple(features.shape) == (2, 32, 20, 2)
