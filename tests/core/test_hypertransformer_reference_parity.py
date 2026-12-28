import math

import torch
from torch import nn

from hypertor.core.common import OptimizerConfig
from hypertor.core.initialization import init_glorot_uniform
from hypertor.core.transformer import EncoderDecoderModel, TransformerParams
from hypertor.core.util import make_optimizer


def test_dense_layers_use_tensorflow_glorot_uniform_defaults():
    layer = nn.Linear(7, 5)
    init_glorot_uniform(layer)
    bound = math.sqrt(6.0 / (7 + 5))
    assert float(layer.weight.abs().max()) <= bound + 1e-6
    assert torch.count_nonzero(layer.bias) == 0


def test_transformer_dropout_remains_active_during_meta_evaluation():
    params = TransformerParams(
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dropout_rate=0.5,
        layer_dropout_prob=0.0,
    )
    model = EncoderDecoderModel(params).eval()
    inputs = torch.randn(2, 4, 8)

    torch.manual_seed(101)
    _, stochastic_a = model(inputs, is_training=True)
    _, stochastic_b = model(inputs, is_training=True)
    assert not torch.allclose(stochastic_a, stochastic_b)

    _, deterministic_a = model(inputs, is_training=False)
    _, deterministic_b = model(inputs, is_training=False)
    assert torch.allclose(deterministic_a, deterministic_b)


def test_hypertransformer_optimizer_matches_reference_sgd_decay():
    model = nn.Linear(2, 1)
    optimizer, scheduler = make_optimizer(
        model,
        None,
        OptimizerConfig(
            learning_rate=0.1,
            learning_rate_decay_steps=2,
            learning_rate_decay_rate=0.5,
        ),
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.defaults["momentum"] == 0.0
    assert optimizer.defaults["weight_decay"] == 0.0
    assert optimizer.param_groups[0]["lr"] == 0.1

    for _ in range(2):
        optimizer.step()
        scheduler.step()
    assert math.isclose(optimizer.param_groups[0]["lr"], 0.05, rel_tol=1e-7)


def test_layerwise_deterministic_inference_inverts_cnn_training_flag():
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
        assert dummy.cnn_training is (not deterministic)


def test_reference_batch_norm_uses_current_batch_statistics_in_eval():
    from hypertor.core.normalization import HyperTransformerBatchNorm2d

    norm = HyperTransformerBatchNorm2d(1, eps=1e-3, momentum=0.01)
    norm.eval()
    first = norm(torch.tensor([[[[1.0, 3.0]]]]))
    second = norm(torch.tensor([[[[10.0, 14.0]]]]))
    assert torch.allclose(first.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(second.mean(), torch.tensor(0.0), atol=1e-5)


def test_reference_transformer_dropout_and_optimizer_defaults():
    assert TransformerParams().dropout_rate == 0.1
    optimizer_config = OptimizerConfig()
    assert optimizer_config.learning_rate == 1e-3
    assert optimizer_config.learning_rate_decay_rate == 1.0
