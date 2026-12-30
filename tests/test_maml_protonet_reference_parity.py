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
from hypertor.core.common_ht import LayerwiseModelConfig  # noqa: E402
from hypertor.core.layerwise import ConvLayer  # noqa: E402
from hypertor.core.normalization import HyperTransformerBatchNorm2d  # noqa: E402
from hypertor.core.transformer import (  # noqa: E402
    DecoderLayer,
    EncoderLayer,
    TransformerParams,
)


def test_vendored_protonet_does_not_import_torchvision():
    import subprocess

    code = """
import sys
from importlib.abc import MetaPathFinder
class NoVision(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torchvision' or fullname.startswith('torchvision.'):
            raise RuntimeError('unrelated torchvision import: ' + fullname)
sys.meta_path.insert(0, NoVision())
sys.path.insert(0, sys.argv[1])
from easyfsl.methods import PrototypicalNetworks
from easyfsl.methods.prototypical_networks import PrototypicalNetworks as Direct
assert PrototypicalNetworks is Direct
"""
    subprocess.run([sys.executable, "-c", code, str(PROTONET_DIR)], check=True)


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


def _assert_batch_dependent(module, sample):
    module.eval()
    with torch.no_grad():
        alone = module(sample)
        distractor = torch.randn_like(sample) * 100.0 + 50.0
        batched = module(torch.cat((sample, distractor), dim=0))[:1]
    assert not torch.allclose(alone, batched, atol=1e-6, rtol=1e-5)


def _assert_sample_independent(module, sample):
    module.eval()
    with torch.no_grad():
        alone = module(sample)
        distractor = torch.randn_like(sample) * 100.0 + 50.0
        batched = module(torch.cat((sample, distractor), dim=0))[:1]
    torch.testing.assert_close(alone, batched, atol=1e-6, rtol=1e-5)


def _assert_reference_batch_norm(norms, *, running_stats_in_eval=False):
    assert len(norms) == 3
    assert all(isinstance(module, nn.BatchNorm2d) for module in norms)
    assert all(module.affine for module in norms)
    assert all(module.track_running_stats for module in norms)
    assert all(module.eps == 1e-3 for module in norms)
    assert all(module.momentum == 0.01 for module in norms)
    assert all(
        module.use_running_stats_in_eval is running_stats_in_eval
        for module in norms
    )


def _assert_reference_cnn_block_order(module):
    layers = list(module.children())
    for start in (0, 4, 8):
        assert isinstance(layers[start], nn.Conv2d)
        assert isinstance(layers[start + 1], nn.ReLU)
        assert isinstance(layers[start + 2], nn.MaxPool2d)
        assert isinstance(layers[start + 3], HyperTransformerBatchNorm2d)


def test_maml_defaults_to_hypertransformer_style_batch_norm():
    net = maml_tor.build_model(n_way=3, channels=4)
    norms = _normalization_layers(net)
    _assert_reference_batch_norm(norms)
    _assert_reference_cnn_block_order(net)
    assert maml_tor.parser().parse_args([]).norm == "batch"
    _assert_batch_dependent(net, torch.randn(1, 1, 3, 32))


def test_maml_reference_batch_norm_is_safe_inside_second_order_meta_step():
    torch.manual_seed(11)
    net = maml_tor.build_model(n_way=2, channels=4)
    norms = _normalization_layers(net)
    _assert_reference_batch_norm(norms)
    before = [module.running_mean.clone() for module in norms]
    optimizer = torch.optim.SGD(net.parameters(), lr=0.0)
    xs = torch.randn(4, 1, 3, 32)
    ys = torch.tensor([0, 0, 1, 1])
    xq = torch.randn(4, 1, 3, 32)
    yq = torch.tensor([0, 1, 0, 1])

    loss, accuracy = maml_tor.meta_step(
        net, optimizer, [(xs, ys, xq, yq)], steps=1, lr=0.1
    )

    assert torch.isfinite(loss)
    assert torch.isfinite(accuracy)
    assert any(
        not torch.equal(old, module.running_mean)
        for old, module in zip(before, norms)
    )
    assert all(module.num_batches_tracked.item() == 2 for module in norms)


def test_protonet_defaults_to_hypertransformer_style_batch_norm():
    encoder = protonet_tor.build_encoder(channels=4)
    norms = _normalization_layers(encoder)
    _assert_reference_batch_norm(norms)
    _assert_reference_cnn_block_order(encoder)
    parsed = protonet_tor.parser().parse_args([])
    assert parsed.norm == "batch"
    _assert_batch_dependent(encoder, torch.randn(1, 1, 3, 32))
    assert parsed.task_num == 1
    assert parsed.epochs == 200
    assert parsed.episodes_per_epoch == 500
    assert parsed.scheduler_milestones == [120, 160]
    assert parsed.val_every is None
    assert parsed.val_episodes == 100

def test_group_and_running_batch_norm_remain_explicit_ablations():
    maml_group = _normalization_layers(maml_tor.build_model(3, channels=4, norm="group"))
    proto_group = _normalization_layers(protonet_tor.build_encoder(channels=4, norm="group"))
    assert len(maml_group) == len(proto_group) == 3
    assert all(isinstance(module, nn.GroupNorm) for module in maml_group + proto_group)

    maml_batch = _normalization_layers(maml_tor.build_model(3, channels=4, norm="batch"))
    proto_batch = _normalization_layers(protonet_tor.build_encoder(channels=4, norm="batch"))
    assert len(maml_batch) == len(proto_batch) == 3
    _assert_reference_batch_norm(maml_batch)
    _assert_reference_batch_norm(proto_batch)

    maml_running = _normalization_layers(
        maml_tor.build_model(3, channels=4, norm="running-batch")
    )
    proto_running = _normalization_layers(
        protonet_tor.build_encoder(channels=4, norm="running-batch")
    )
    _assert_reference_batch_norm(maml_running, running_stats_in_eval=True)
    _assert_reference_batch_norm(proto_running, running_stats_in_eval=True)
    _assert_sample_independent(
        maml_tor.build_model(3, channels=4, norm="running-batch"),
        torch.randn(1, 1, 3, 32),
    )
    _assert_sample_independent(
        protonet_tor.build_encoder(channels=4, norm="running-batch"),
        torch.randn(1, 1, 3, 32),
    )


def test_hypertor_norm_families_match_google_hypertransformer_reference():
    # The official HT Transformer uses LayerNorm(epsilon=1e-6) on the hidden
    # dimension; the target CNN uses BatchNorm after each convolution.
    params = TransformerParams(query_key_dim=8, internal_dim=16, num_layers=1, heads=2)
    encoder_layer = EncoderLayer(params)
    assert isinstance(encoder_layer.layer_norm_1, nn.LayerNorm)
    assert isinstance(encoder_layer.layer_norm_2, nn.LayerNorm)
    assert encoder_layer.layer_norm_1.eps == 1e-6
    assert encoder_layer.layer_norm_2.eps == 1e-6
    decoder_layer = DecoderLayer(params)
    assert all(
        isinstance(norm, nn.LayerNorm)
        for norm in (
            decoder_layer.layer_norm_1,
            decoder_layer.layer_norm_2,
            decoder_layer.layer_norm_3,
        )
    )
    assert all(
        norm.eps == 1e-6
        for norm in (
            decoder_layer.layer_norm_1,
            decoder_layer.layer_norm_2,
            decoder_layer.layer_norm_3,
        )
    )

    config = LayerwiseModelConfig(
        num_labels=3,
        default_num_channels=4,
        num_transformer_samples=4,
        num_cnn_samples=4,
    )
    cnn_layer = ConvLayer(
        name="norm_parity_test",
        model_config=config,
        output_dim=4,
        kernel_size=3,
        num_features=4,
        feature_layers=1,
        maxpool_size=2,
    )
    cnn_layer._setup(torch.randn(2, 1, 3, 32))
    assert isinstance(cnn_layer.bn, HyperTransformerBatchNorm2d)
    assert cnn_layer.bn.track_running_stats
    assert cnn_layer.bn.eps == 1e-3
    assert cnn_layer.bn.momentum == 0.01
    assert cnn_layer.act_after_bn is False
    cnn_layer.eval()
    sample = torch.randn(1, 1, 3, 32)
    with torch.no_grad():
        running_mean_before = cnn_layer.bn.running_mean.clone()
        alone = cnn_layer(sample, training=False)
        distractor = torch.randn_like(sample) * 100.0 + 50.0
        together = cnn_layer(torch.cat((sample, distractor), dim=0), training=False)[:1]
    assert not torch.allclose(alone, together, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(running_mean_before, cnn_layer.bn.running_mean)
    assert not cnn_layer.bn.training


def test_experiment_wrappers_use_reference_batch_norm_and_new_output_tags():
    maml_script = (ROOT / "data/exps/MAML/run_maml_all.sh").read_text()
    protonet_script = (ROOT / "data/exps/ProtoNet/run_protonet_all.sh").read_text()
    assert "--norm batch" in maml_script
    assert "mamlref_v12_hypertransformer_batch_bn" in maml_script
    assert "--norm batch" in protonet_script
    assert "protonetref_v12_hypertransformer_batch_bn" in protonet_script

def test_protonet_meta_step_uses_easyfsl_sample_mean_cross_entropy():
    torch.manual_seed(7)
    net = protonet_tor.build_model(channels=4, norm="batch")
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
    net = protonet_tor.build_model(channels=4, norm="batch")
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
    assert abs(result["micro_accuracy_pct"] - (600.0 / 7.0)) < 1e-6
    assert abs(result["accuracy_pct"] - 93.75) < 1e-5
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
    assert abs(result["micro_accuracy_pct"] - (600.0 / 7.0)) < 1e-6
    assert abs(result["accuracy_pct"] - 93.75) < 1e-5
    assert abs(result["episode_accuracy_mean_pct"] - 90.0) < 1e-5
