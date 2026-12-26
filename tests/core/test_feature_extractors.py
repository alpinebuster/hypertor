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


@pytest.mark.parametrize("extractor_kind", ["2d", "darkflow"])
def test_support_conditioned_bn_uses_episode_stats_in_train_and_eval(extractor_kind):
    torch.manual_seed(7)
    if extractor_kind == "2d":
        model = SharedMultilayerFeatureExtractor(
            in_channels=3,
            feature_layers=3,
            feature_dim=8,
            kernel_size=3,
            padding="same",
            use_bn=True,
            support_conditioned_bn=True,
            name="support_bn_2d",
        )
        x = torch.randn(8, 3, 32, 32)
    else:
        model = DarkflowSharedMultilayerFeatureExtractor(
            in_channels=8,
            feature_layers=3,
            feature_dim=8,
            kernel_size=3,
            padding="same",
            use_bn=True,
            support_conditioned_bn=True,
            name="support_bn_1d",
        )
        # (B, F, C, T)
        x = torch.randn(8, 3, 8, 32)

    bn_layers = list(model.bns)
    running_before = [
        (
            bn.running_mean.detach().clone(),
            bn.running_var.detach().clone(),
            bn.num_batches_tracked.detach().clone(),
        )
        for bn in bn_layers
    ]

    model.train()
    train_output = model(x)
    model.eval()
    eval_output = model(x)

    # Support-conditioned BN must not switch to stale meta-training running
    # statistics when the outer model enters eval mode.
    torch.testing.assert_close(train_output, eval_output, rtol=1e-5, atol=1e-6)
    for bn, (mean, var, batches) in zip(bn_layers, running_before):
        torch.testing.assert_close(bn.running_mean, mean)
        torch.testing.assert_close(bn.running_var, var)
        torch.testing.assert_close(bn.num_batches_tracked, batches)


@pytest.mark.parametrize("use_darkflow", [True, False])
def test_shared_feature_extractor_factory_propagates_support_conditioned_bn(
    use_darkflow,
):
    config = LayerwiseModelConfig(
        shared_feature_extractor="3-layer-bn",
        shared_input_dim=3,
        shared_features_dim=8,
        use_darkflow=use_darkflow,
        support_conditioned_bn=True,
    )
    model = get_shared_feature_extractor(config)
    assert model is not None
    assert model.support_conditioned_bn is True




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



def test_shared_feature_extractor_applies_relu_after_conv_and_batch_norm():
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
