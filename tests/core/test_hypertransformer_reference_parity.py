import math
from types import SimpleNamespace

import torch
from torch import nn

from hypertor.core.common import OptimizerConfig, TrainConfig
from hypertor.core.initialization import init_glorot_uniform
from hypertor.core.transformer import EncoderDecoderModel, TransformerParams
from hypertor.core.util import make_optimizer


def test_dense_layers_use_tensorflow_glorot_uniform_defaults():
    layer = nn.Linear(7, 5)
    init_glorot_uniform(layer)
    bound = math.sqrt(6.0 / (7 + 5))
    assert float(layer.weight.detach().abs().max()) <= bound + 1e-6
    assert torch.count_nonzero(layer.bias) == 0


def test_training_factory_applies_glorot_after_lazy_model_setup(monkeypatch, tmp_path):
    from hypertor import train

    monkeypatch.setattr(train, "FLAGS", SimpleNamespace(train_log_dir=str(tmp_path)))

    class LazyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(7, 5)
            with torch.no_grad():
                self.projection.weight.fill_(99.0)
                self.projection.bias.fill_(99.0)

        def setup(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(
        train.layerwise, "build_model", lambda *_args, **_kwargs: LazyModel()
    )
    dataset = SimpleNamespace(
        transformer_samples=torch.zeros(2, 1, 1, 1),
        transformer_labels=torch.zeros(2, dtype=torch.long),
        transformer_masks=None,
    )
    state = train.create_layerwise_model(
        TrainConfig(train_steps=1),
        SimpleNamespace(cnn_model_name="fake"),
        dataset,
        OptimizerConfig(),
    )

    layer = state.model.projection
    bound = math.sqrt(6.0 / (7 + 5))
    assert float(layer.weight.detach().abs().max()) <= bound + 1e-6
    assert torch.count_nonzero(layer.bias) == 0


def test_transformer_dropout_follows_module_training_mode():
    params = TransformerParams(
        query_key_dim=8, internal_dim=16, num_layers=1, heads=2, dropout_rate=0.5,
    )
    model = EncoderDecoderModel(params)
    inputs = torch.randn(2, 4, 8)

    torch.manual_seed(101)
    model.train()
    stochastic_a = model(inputs)
    stochastic_b = model(inputs)
    assert not torch.allclose(stochastic_a, stochastic_b)

    model.eval()
    deterministic_a = model(inputs)
    deterministic_b = model(inputs)
    torch.testing.assert_close(deterministic_a, deterministic_b)


def test_hypertor_default_optimizer_matches_reference_sgd_exponential_decay():
    model = nn.Linear(2, 1)
    optimizer, scheduler = make_optimizer(
        TrainConfig(train_steps=6),
        OptimizerConfig(
            optimizer="sgd",
            learning_rate=0.1,
            learning_momentum=0.0,
            lr_decay_steps=4,
            lr_decay_rate=0.5,
        ),
        model,
    )
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["momentum"] == 0.0
    for step in range(1, 7):
        optimizer.step()
        scheduler.step()
        expected = 0.1 * (0.5 ** (step / 4))
        assert math.isclose(optimizer.param_groups[0]["lr"], expected, abs_tol=1e-8)


def test_layerwise_forward_preserves_cnn_training_flag():
    import inspect

    from hypertor.core.layerwise import LayerwiseModel

    class DummyLayerwise:
        def _train(self, *args, **kwargs):
            return object()

        def _evaluate(self, *args, **kwargs):
            self.cnn_training = kwargs["training"]
            return torch.zeros(1)

    parameters = list(inspect.signature(LayerwiseModel.forward).parameters.values())[1:]
    for deterministic in (True, False):
        kwargs = {}
        for parameter in parameters:
            if parameter.name == "deterministic_inference":
                kwargs[parameter.name] = deterministic
            elif parameter.default is not inspect.Parameter.empty:
                kwargs[parameter.name] = parameter.default
            elif parameter.name in {"cnn_samples", "transformer_samples"}:
                kwargs[parameter.name] = torch.zeros(1)
            elif "num" in parameter.name:
                kwargs[parameter.name] = 1
            else:
                kwargs[parameter.name] = None
        dummy = DummyLayerwise()
        LayerwiseModel.forward(dummy, **kwargs)
        assert dummy.cnn_training is deterministic


def test_reference_batch_norm_uses_current_batch_statistics_in_eval():
    from hypertor.core.normalization import HyperTransformerBatchNorm2d

    norm = HyperTransformerBatchNorm2d(1)
    norm.eval()
    first = norm(torch.tensor([[[[1.0, 3.0]]]]))
    second = norm(torch.tensor([[[[10.0, 14.0]]]]))
    assert torch.allclose(first.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(second.mean(), torch.tensor(0.0), atol=1e-5)


def test_reference_transformer_dropout_and_optimizer_defaults():
    assert TransformerParams(query_key_dim=8, internal_dim=16, num_layers=1).dropout_rate == 0.0
    optimizer_config = OptimizerConfig()
    assert optimizer_config.optimizer == "sgd"
    assert optimizer_config.learning_rate == 1e-3
    assert optimizer_config.learning_momentum == 0.0
    assert optimizer_config.lr_decay_rate == 1.0


def test_omniglot_reference_model_initializes_trains_and_restores(monkeypatch, tmp_path):
    """Use the real 20-way 5-shot architecture, not a mocked nn.Module."""
    from hypertor import train
    from hypertor.core import common_ht, layerwise

    monkeypatch.setattr(train, "FLAGS", SimpleNamespace(train_log_dir=str(tmp_path)))
    torch.manual_seed(2022)
    labels = torch.arange(20).repeat_interleave(5)
    dataset = common_ht.DatasetSamples(
        transformer_samples=torch.randn(100, 1, 28, 28),
        transformer_labels=labels,
        cnn_samples=torch.randn(100, 1, 28, 28),
        cnn_labels=labels.clone(),
    )
    config = common_ht.LayerwiseModelConfig(
        num_labels=20,
        num_transformer_samples=100,
        num_cnn_samples=100,
        flows_shape=(28, 28),
        cnn_model_name="maxpool-4-layer",
        num_features=8,
        default_num_channels=8,
        embedding_dim=32,
        num_layers=3,
        heads=2,
        stride=1,
        shared_feature_extractor="4-layer",
        shared_input_dim=1,
        shared_features_dim=32,
        shared_feature_extractor_padding="same",
        weight_allocation=common_ht.WeightAllocation.OUTPUT_CHANNEL,
        use_darkflow=False,
        use_variable_proto=False,
    )
    state = train.create_layerwise_model(
        TrainConfig(train_steps=2),
        config,
        dataset,
        OptimizerConfig(learning_rate=0.02, lr_decay_steps=100000, lr_decay_rate=0.95),
    )
    model = state.model
    # BaseCNNLayer must inherit the normal nn.Module.apply(callback) API.
    assert type(model.layers[0]).apply is nn.Module.apply
    visited = []
    model.apply(visited.append)
    assert model.layers[0] in visited
    assert any(isinstance(module, nn.Linear) for module in visited)

    def predict(net):
        return net(dataset.transformer_samples, dataset.transformer_labels, dataset.cnn_samples)

    model.train()
    for _ in range(2):
        state.optimizer.zero_grad()
        predictions = predict(model)
        assert predictions.shape == (100, 20)
        loss = nn.functional.cross_entropy(predictions, dataset.cnn_labels)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g) > 0 for g in gradients)
        state.optimizer.step()
        state.scheduler.step()

    # The evaluation entry point materializes lazy layers, initializes them
    # recursively, then restores the trained state_dict with strict=True.
    model.eval()
    restored = layerwise.build_model(config.cnn_model_name, config, dataset)
    with torch.no_grad():
        restored.setup(dataset.transformer_samples, dataset.transformer_labels)
        restored.apply(init_glorot_uniform)
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.eval()
        torch.testing.assert_close(predict(restored), predict(model))
