"""Regression tests for the traffic-adapted MAML and EasyFSL ProtoNet baselines."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[1]
PROTONET_DIR = ROOT / "data" / "exps" / "ProtoNet"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import the vendored EasyFSL package with a temporary path entry. Do not leave
# ProtoNet's own `scripts/` package on sys.path: the repository root also has a
# top-level `scripts/` namespace used by unrelated tests.
sys.path.insert(1, str(PROTONET_DIR))
try:
    from easyfsl.methods.prototypical_networks import PrototypicalNetworks  # noqa: F401,E402
finally:
    sys.path.remove(str(PROTONET_DIR))

from data.exps.MAML import maml_tor  # noqa: E402
from data.exps.ProtoNet import protonet_tor  # noqa: E402


def test_maml_support_and_query_losses_are_reference_cross_entropy():
    torch.manual_seed(3)
    net = nn.Linear(4, 3)
    x = torch.randn(7, 4)
    y = torch.tensor([0, 0, 0, 0, 1, 2, 2])
    params = dict(net.named_parameters())
    logits = net(x)
    actual = maml_tor.support_loss(net, params, {}, x, y)
    torch.testing.assert_close(actual, F.cross_entropy(logits, y))

    xs, ys = x[:4], torch.tensor([0, 0, 1, 2])
    xq, yq = x, y
    query_loss, _ = maml_tor.task_loss(net, params, {}, xs, ys, xq, yq, 0, 0.1)
    torch.testing.assert_close(query_loss, F.cross_entropy(logits, yq))


def test_maml_meta_step_matches_reference_sum_of_second_order_task_gradients():
    torch.manual_seed(5)
    net = nn.Linear(3, 2)
    reference = copy.deepcopy(net)
    tasks = []
    for _ in range(3):
        xs = torch.randn(4, 3)
        ys = torch.tensor([0, 0, 1, 1])
        xq = torch.randn(5, 3)
        yq = torch.tensor([0, 0, 0, 1, 1])
        tasks.append((xs, ys, xq, yq))

    optimizer = torch.optim.SGD(net.parameters(), lr=0.0)
    maml_tor.meta_step(net, optimizer, tasks, steps=2, lr=0.1)

    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.0)
    reference_optimizer.zero_grad(set_to_none=True)
    initial_params = dict(reference.named_parameters())
    for xs, ys, xq, yq in tasks:
        params = initial_params
        for _ in range(2):
            support_logits = functional_call(reference, params, (xs,))
            support_loss = F.cross_entropy(support_logits, ys)
            gradients = torch.autograd.grad(
                support_loss, tuple(params.values()), create_graph=True
            )
            params = {
                name: value - 0.1 * gradient
                for (name, value), gradient in zip(params.items(), gradients)
            }
        query_logits = functional_call(reference, params, (xq,))
        F.cross_entropy(query_logits, yq).backward()

    for actual, expected in zip(net.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-7, rtol=1e-6)


def test_maml_reference_optimizer_defaults():
    args = SimpleNamespace(meta_lr=1e-3, weight_decay=0.0)
    net = nn.Linear(2, 2)
    optimizer = maml_tor.build_meta_optimizer(net, args)
    assert isinstance(optimizer, torch.optim.Adam)
    assert not isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == 1e-3
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    parsed = maml_tor.parser().parse_args([])
    assert parsed.task_num == 32
    assert parsed.weight_decay == 0.0
    assert parsed.inner_steps == 5
    assert parsed.inner_lr == 0.1


def _normalization_layers(module):
    return [
        child
        for child in module.modules()
        if isinstance(child, (nn.GroupNorm, nn.BatchNorm2d))
    ]


def _assert_sample_independent(module, sample):
    module.eval()
    with torch.no_grad():
        alone = module(sample)
        distractor = torch.randn_like(sample) * 100.0 + 50.0
        batched = module(torch.cat((sample, distractor), dim=0))[:1]
    torch.testing.assert_close(alone, batched, atol=1e-6, rtol=1e-5)


def test_maml_defaults_to_sample_independent_group_norm():
    net = maml_tor.build_model(n_way=3, channels=4)
    norms = _normalization_layers(net)
    assert len(norms) == 3
    assert all(isinstance(module, nn.GroupNorm) for module in norms)
    assert not any("running_mean" in name for name, _ in net.named_buffers())
    assert maml_tor.parser().parse_args([]).norm == "group"
    _assert_sample_independent(net, torch.randn(1, 1, 3, 32))


def test_protonet_defaults_to_sample_independent_group_norm():
    encoder = protonet_tor.build_encoder(channels=4)
    norms = _normalization_layers(encoder)
    assert len(norms) == 3
    assert all(isinstance(module, nn.GroupNorm) for module in norms)
    assert not any("running_mean" in name for name, _ in encoder.named_buffers())
    parsed = protonet_tor.parser().parse_args([])
    assert parsed.norm == "group"
    _assert_sample_independent(encoder, torch.randn(1, 1, 3, 32))
    assert parsed.task_num == 1
    assert parsed.epochs == 200
    assert parsed.episodes_per_epoch == 500
    assert parsed.scheduler_milestones == [120, 160]
    assert parsed.val_every is None
    assert parsed.val_episodes == 100


def test_experiment_wrappers_use_group_norm_and_new_output_tags():
    maml_script = (ROOT / "data/exps/MAML/run_maml_all.sh").read_text()
    protonet_script = (ROOT / "data/exps/ProtoNet/run_protonet_all.sh").read_text()
    assert "--norm group" in maml_script
    assert "mamlref_v10_groupnorm" in maml_script
    assert "--norm group" in protonet_script
    assert "protonetref_v10_groupnorm" in protonet_script


def test_protonet_meta_step_uses_easyfsl_sample_mean_cross_entropy():
    torch.manual_seed(7)
    net = protonet_tor.build_model(channels=4, norm="running-batch")
    reference = copy.deepcopy(net)
    xs = torch.randn(4, 1, 3, 32)
    ys = torch.tensor([0, 0, 1, 1])
    xq = torch.randn(5, 1, 3, 32)
    yq = torch.tensor([0, 0, 0, 0, 1])

    reference.train()
    reference.process_support_set(xs, ys)
    expected_logits = reference(xq)
    expected_loss = F.cross_entropy(expected_logits, yq)

    optimizer = torch.optim.SGD(net.parameters(), lr=0.0)
    net.train()
    actual_loss, actual_accuracy = protonet_tor.meta_step(
        net, optimizer, [(xs, ys, xq, yq)]
    )
    torch.testing.assert_close(actual_loss, expected_loss)
    torch.testing.assert_close(
        actual_accuracy,
        (expected_logits.argmax(dim=1) == yq).float().mean(),
    )


def test_protonet_reference_optimizer_and_scheduler():
    args = SimpleNamespace(
        meta_lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        scheduler_milestones=[120, 160],
        scheduler_gamma=0.1,
        epochs=200,
        episodes_per_epoch=500,
        task_num=1,
    )
    net = nn.Linear(2, 2)
    optimizer = protonet_tor.build_optimizer(net, args)
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert optimizer.param_groups[0]["momentum"] == 0.9
    assert optimizer.param_groups[0]["weight_decay"] == 5e-4
    scheduler = protonet_tor.build_scheduler(optimizer, args)
    assert isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR)
    assert list(scheduler.milestones.elements()) == [120, 160]


def test_both_baselines_keep_hypertor_three_feature_order():
    expected = (
        "signed_log_packet_length",
        "signed_log_relative_time",
        "signed_log_iat",
    )
    assert maml_tor.MAML_INPUT_FEATURE_NAMES == expected
    assert protonet_tor.PROTONET_INPUT_FEATURE_NAMES == expected


def test_protonet_train_runs_epoch_scheduler_with_reference_defaults():
    torch.manual_seed(11)
    net = protonet_tor.build_model(channels=4, norm="running-batch")
    args = SimpleNamespace(
        meta_lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        scheduler_milestones=[1],
        scheduler_gamma=0.1,
        epochs=2,
        episodes_per_epoch=1,
        task_num=1,
        train_steps=2,
        log_every=10,
    )

    def episode():
        return (
            torch.randn(4, 1, 3, 32),
            torch.tensor([0, 0, 1, 1]),
            torch.randn(4, 1, 3, 32),
            torch.tensor([0, 0, 1, 1]),
        )

    seconds, memory = protonet_tor.train(
        net, episode, args, torch.device("cpu"), selector=None
    )
    assert seconds >= 0
    assert memory is None


def test_protonet_evaluation_accuracy_is_sample_weighted_like_easyfsl():
    class LogitModel(nn.Module):
        def process_support_set(self, support, labels):
            self.support_labels = labels

        def forward(self, query_logits):
            return query_logits

    episodes = iter(
        [
            (
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                torch.tensor(
                    [[9.0, 0.0], [9.0, 0.0], [0.0, 9.0], [9.0, 0.0], [0.0, 9.0]]
                ),
                torch.tensor([0, 0, 0, 0, 1]),
            ),
            (
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                torch.tensor([[9.0, 0.0], [0.0, 9.0]]),
                torch.tensor([0, 1]),
            ),
        ]
    )
    args = SimpleNamespace(warmup=0, eval_seed=17, eval_episodes=2)
    result = protonet_tor.evaluate(
        LogitModel(), lambda: next(episodes), args, torch.device("cpu")
    )
    # First task: 4/5 correct; second task: 2/2 correct => 6/7 overall.
    assert abs(result["accuracy_pct"] - (600.0 / 7.0)) < 1e-6
    assert abs(result["episode_accuracy_mean_pct"] - 90.0) < 1e-5


def test_maml_evaluation_accuracy_is_sample_weighted_like_reference():
    episodes = iter(
        [
            (
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                torch.tensor(
                    [[9.0, 0.0], [9.0, 0.0], [0.0, 9.0], [9.0, 0.0], [0.0, 9.0]]
                ),
                torch.tensor([0, 0, 0, 0, 1]),
            ),
            (
                torch.empty(0),
                torch.empty(0, dtype=torch.long),
                torch.tensor([[9.0, 0.0], [0.0, 9.0]]),
                torch.tensor([0, 1]),
            ),
        ]
    )
    args = SimpleNamespace(
        test_inner_steps=0,
        inner_lr=0.1,
        warmup=0,
        eval_seed=19,
        eval_episodes=2,
    )
    result = maml_tor.evaluate(
        nn.Identity(), lambda: next(episodes), args, torch.device("cpu")
    )
    assert abs(result["accuracy_pct"] - (600.0 / 7.0)) < 1e-6
    assert abs(result["episode_accuracy_mean_pct"] - 90.0) < 1e-5
