import torch
import torch.nn as nn
import pytest

from hypertor.core.common_ht import LayerwiseModelConfig
from hypertor.core.feature_extractors import (
    SimpleConvFeatureExtractor,
    SharedMultilayerFeatureExtractor,
    PassthroughFeatureExtractor,
    DarkflowSharedMultilayerFeatureExtractor,
    get_shared_feature_extractor,
)


@pytest.mark.parametrize("feature_layers", [1, 3, 5])
def test_simple_basic(feature_layers):
    """
    [B, C, H, W] → [B, feature_dim, H_i, W_i] → [B, feature_dim, 1, 1] → [B, feature_layers*feature_dim]
    """
    B, C, H, W = 2, 3, 64, 64
    feature_dim = 8

    model = SimpleConvFeatureExtractor(
        in_channels=C,
        input_size=W,
        feature_layers=feature_layers,
        feature_dim=feature_dim,
        kernel_size=3,
        padding="valid",
        name="test_basic",
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, feature_layers * feature_dim)


@pytest.mark.parametrize("padding", ["valid", "same"])
@pytest.mark.parametrize("feature_layers", [1, 3, 5])
def test_simple_multi_layer_padding(padding, feature_layers):
    B, C, H, W = 2, 3, 64, 64
    feature_dim = 8

    model = SimpleConvFeatureExtractor(
        in_channels=C,
        input_size=W,
        feature_layers=feature_layers,
        feature_dim=feature_dim,
        kernel_size=3,
        padding=padding,
        name="test_multi_layer_padding",
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, feature_layers * feature_dim)


@pytest.mark.parametrize("use_bn", [True, False])
@pytest.mark.parametrize("feature_layers", [1, 3, 5])
def test_shared_basic(use_bn, feature_layers):
    B, C, H, W = 4, 3, 64, 64
    feature_dim = 8

    model = SharedMultilayerFeatureExtractor(
        in_channels=C,
        feature_layers=feature_layers,
        feature_dim=feature_dim,
        kernel_size=3,
        padding="valid",
        use_bn=use_bn,
        name="test_shared_basic",
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, feature_dim)


@pytest.mark.parametrize("padding", ["valid", "same"])
@pytest.mark.parametrize("feature_layers", [1, 3, 5])
def test_shared_multi_layer_padding(padding, feature_layers):
    B, C, H, W = 4, 3, 64, 64
    feature_dim = 8

    model = SharedMultilayerFeatureExtractor(
        in_channels=C,
        feature_layers=feature_layers,
        feature_dim=feature_dim,
        kernel_size=3,
        padding=padding,
        name="test_shared_multi_layer_padding",
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, feature_dim)


def test_pass_basic():
    B, C, H, W = 4, 3, 64, 64
    model = PassthroughFeatureExtractor(name="test_pass_basic")

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, C * H * W)


class _DummyWrapFeatureExtractor(nn.Module):
    def __init__(self, name: str, out_dim: int = 7):
        super().__init__()
        self.name = name
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return torch.ones(B, self.out_dim)


def test_pass_with_wrap_class():
    B, C, H, W = 4, 3, 64, 64
    D = 7

    model = PassthroughFeatureExtractor(
        wrap_class=lambda name: _DummyWrapFeatureExtractor(name, out_dim=D),
        name="test_pass_with_wrap_class",
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, C * H * W + D)


@pytest.mark.parametrize("use_bn", [True, False])
@pytest.mark.parametrize("feature_layers", [1, 3, 5])
def test_darkflow_shared_basic(use_bn, feature_layers):
    B, C, H, W = 4, 3, 64, 64
    feature_dim = 8

    # (B, F, C, T) → (B*F, C, T)
    model = DarkflowSharedMultilayerFeatureExtractor(
        in_channels=H,
        feature_layers=feature_layers,
        feature_dim=feature_dim,
        kernel_size=3,
        padding="valid",
        name="test_shared_basic",
        use_bn=use_bn,
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, feature_dim)


@pytest.mark.parametrize("padding", ["valid", "same"])
@pytest.mark.parametrize("feature_layers", [1, 3, 5])
def test_darkflow_shared_multi_layer_padding(padding, feature_layers):
    B, C, H, W = 4, 3, 64, 64
    feature_dim = 8

    # (B, F, C, T) → (B*F, C, T)
    model = DarkflowSharedMultilayerFeatureExtractor(
        in_channels=H,
        feature_layers=feature_layers,
        feature_dim=feature_dim,
        kernel_size=3,
        padding=padding,
        name="test_shared_multi_layer_padding",
    )

    x = torch.randn(B, C, H, W)
    y = model(x)

    assert y.shape == (B, feature_dim)


@pytest.mark.parametrize("use_darkflow", [True, False])
def test_shared_feature_extractor_batch_norm_uses_tensorflow_defaults(use_darkflow):
    config = LayerwiseModelConfig(
        shared_feature_extractor="3-layer-bn",
        shared_input_dim=3,
        shared_features_dim=8,
        use_darkflow=use_darkflow,
    )
    model = get_shared_feature_extractor(config)
    assert model is not None
    assert len(model.bns) == 3
    for bn in model.bns:
        assert bn.eps == pytest.approx(1e-3)
        assert bn.momentum == pytest.approx(0.01)


def test_simple_conv_same_padding_uses_each_layer_kernel_and_stride():
    model = SimpleConvFeatureExtractor(
        in_channels=3,
        input_size=64,
        feature_layers=3,
        feature_dim=8,
        kernel_size=3,
        padding="same",
        name="test_same_padding_geometry",
    )
    spatial_shapes = []
    hooks = [
        conv.register_forward_hook(
            lambda _module, _inputs, output: spatial_shapes.append(
                tuple(output.shape[-2:])
            )
        )
        for conv in model.convs
    ]

    output = model(torch.randn(2, 3, 64, 64))
    for hook in hooks:
        hook.remove()

    assert output.shape == (2, 3 * 8)
    assert spatial_shapes == [(32, 32), (16, 16), (16, 16)]
    assert [conv.kernel_size for conv in model.convs] == [(3, 3), (3, 3), (3, 3)]



def test_shared_feature_extractor_applies_relu_before_batch_norm():
    model = SharedMultilayerFeatureExtractor(
        in_channels=1,
        feature_layers=1,
        feature_dim=1,
        kernel_size=1,
        padding="valid",
        use_bn=True,
        name="test_shared_relu_before_bn",
    )
    with torch.no_grad():
        model.convs[0].weight.fill_(0.0)
        model.convs[0].bias.fill_(1.0)
        model.bns[0].running_mean.fill_(2.0)
        model.bns[0].running_var.fill_(1.0)
    model.eval()
    output = model(torch.ones(2, 1, 4, 4))
    # Conv(1) -> ReLU(1) -> BN((1 - 2) / sqrt(1 + eps)) remains negative.
    assert torch.all(output < 0)



def test_shared_feature_extractor_applies_relu_to_conv_output():
    model = SharedMultilayerFeatureExtractor(
        in_channels=1,
        feature_layers=1,
        feature_dim=1,
        kernel_size=1,
        padding="valid",
        use_bn=False,
        name="test_shared_relu",
    )
    with torch.no_grad():
        model.convs[0].weight.zero_()
        model.convs[0].bias.fill_(-1.0)

    output = model(torch.ones(2, 1, 4, 4))
    torch.testing.assert_close(output, torch.zeros_like(output))



def test_darkflow_shared_factory_propagates_nonlinear_feature_setting():
    config = LayerwiseModelConfig(
        shared_feature_extractor="3-layer",
        shared_input_dim=3,
        shared_features_dim=8,
        use_darkflow=True,
        nonlinear_feature=True,
    )
    model = get_shared_feature_extractor(config)

    assert isinstance(model, DarkflowSharedMultilayerFeatureExtractor)
    assert model.nonlinear_feature is True
    assert model.output_dim == 8


@pytest.mark.parametrize("input_size, expected_layers", [(1, 2), (3, 1), (7, 2)])
def test_reference_simple_conv_retains_only_valid_feature_maps(input_size, expected_layers):
    model = SimpleConvFeatureExtractor(
        in_channels=1,
        input_size=input_size,
        feature_layers=2,
        feature_dim=8,
        kernel_size=3,
        padding="valid",
        name="small_omniglot_map",
    )
    x = torch.randn(4, 1, input_size, input_size)
    visited = []
    handles = [conv.register_forward_hook(lambda m, *_: visited.append(m)) for conv in model.convs]
    try:
        features = model(x)
    finally:
        for handle in handles:
            handle.remove()
    assert len(visited) == expected_layers
    assert features.shape == (4, expected_layers * 8)
    # The upstream nonlinear_feature=False path averages the convolution
    # outputs before ReLU, with no synthetic padding or replacement kernel.
    tensor = x
    expected = []
    for conv in model.convs[:expected_layers]:
        tensor = conv(tensor)
        expected.append(tensor.mean(dim=(-2, -1)))
        tensor = tensor.relu()
    torch.testing.assert_close(features, torch.cat(expected, dim=-1))
