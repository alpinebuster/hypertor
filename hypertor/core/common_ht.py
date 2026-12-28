"""Configuration datastructures."""

import dataclasses
import enum
import functools

from typing import TYPE_CHECKING, Optional, Callable, Literal, Union

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from hypertor.core.datasets import HTDataset
    from hypertor.aug.tcp import tor


@dataclasses.dataclass
class DatasetInfo:
    num_labels: int
    num_samples_per_label: Optional[int]
    transpose_samples: bool = False


@dataclasses.dataclass
class DatasetConfig:
    """Specification of the train or test dataset."""

    # Dataset information
    dataset_name: str

    tcp_aug_config: Optional["tor.TCPAugmentationConfig"] = None
    use_label_subset: Optional[list[int]] = None
    ds_split: str = "train"
    meta_dataset_split: str = "train"
    ds: Optional["HTDataset"] = None
    dataset_info: Optional[DatasetInfo] = None
    per_label_augmentation: bool = False
    cache_path: str = ""
    pcap_path: Optional[str] = ""
    balanced_batches: bool = False
    shuffle_labels_seed: int = 0
    # Zero means use every available sample for each class.
    num_samples_per_label: int = 0
    # Number of unlabeled samples in the training batch (per label)
    num_unlabeled_per_class: int = 0
    # External auxiliary pool: total unknown tokens per episode (not per class).
    num_unlabeled_per_episode: int = 0

    # Data augmentation
    smooth_probability: float = 0.5
    negate_probability: float = 0.0

    augment_individually: bool = False
    pcap_options: dict = dataclasses.field(default_factory=dict)
    # Zero preserves the historical unsplit pool. Positive values split raw
    # flow references before augmentation (same split for all TCP strategies).
    pcap_train_fraction: float = 0.0
    pcap_split_seed: int = 2026
    # Minimum outer-Test original flows reserved by the split. Zero keeps the
    # legacy ratio-only split; positive values move only the shortfall from Train.
    pcap_min_test_flows: int = 0
    # Optional per-global-class labeled Support/Query counts for adaptive PCAP
    # episodes. When present, these override the legacy balanced scalar batch sizes.
    pcap_support_per_class: Optional[dict[int, int]] = None
    pcap_query_per_class: Optional[dict[int, int]] = None
    # Optional aligned clean views; each row still denotes exactly one Flow.
    clean_views: Optional[dict] = None
    # Optional aligned augmented views [flows, variants, C, H, W]. Each Flow
    # remains one sampling unit; the episode sampler selects at most one view.
    augmented_views: Optional[dict] = None

    def auxiliary_count(self, n_way: int) -> int:
        if min(self.num_unlabeled_per_class, self.num_unlabeled_per_episode) < 0:
            raise ValueError("Unlabeled budgets must be nonnegative")
        if self.num_unlabeled_per_class and self.num_unlabeled_per_episode:
            raise ValueError("Specify only one unlabeled budget")
        return self.num_unlabeled_per_episode or n_way * self.num_unlabeled_per_class


@dataclasses.dataclass
class ModelConfig:
    """Common model configuration."""

    # Label parameters
    num_labels: int = 4
    embedding_dim: int = 8

    # Samples
    flows_shape: tuple[int, int] = (3, 32)
    # samples_per_label = num_transformer_samples // self.num_labels
    num_transformer_samples: int = 32
    num_cnn_samples: int = 128

    # CNN parameters
    cnn_dropout_rate: float = 0.1
    cnn_model_name: str = "3-layer"
    use_decoder: bool = False
    add_trainable_weights: bool = False
    var_reg_weight: float = 0.0
    cnn_activation: str = "relu"
    default_num_channels: int = 16

    # Common transformer parameters
    transformer_activation: str = "softmax"
    shared_fe_dropout: float = 0.0
    fe_dropout: float = 0.0
    transformer_nonlinearity: str = "relu"


class WeightAllocation(enum.Enum):
    """Type of the weight allocation by the Transformer.
    e.g. For a kernel with size: [k_H, k_W, C_in, C_out] -> [3, 3, 2, 4]

    1. Spatial
      a) The Transformer outputs 9 embeddings (because of k_H*k_W -> 3*3):
        E(0, 0), E(0, 1), ..., E(2, 2)
      b) The length of each embedding is:
        C_in * C_out = 2 * 4 = 8
      c) Each embedding corresponds to:
        E(i,j) → kernel[i, j, :, :]
            |
            V
        kernel[0, 0, :, :] ← E(0, 0)
        kernel[0, 1, :, :] ← E(0, 1)
            ...
        kernel[2, 2, :, :] ← E(2, 2)
            |
            V
        ┌─────┬─────┬─────┐
        │ E00 │ E01 │ E02 │
        ├─────┼─────┼─────┤
        │ E10 │ E11 │ E12 │
        ├─────┼─────┼─────┤
        │ E20 │ E21 │ E22 │
        └─────┴─────┴─────┘

    2. Output Channel
      a) The Transformer outputs 4 embeddings (because C_out = 4)
        E_0, E_1, E_2, E_3
      b) The length of each embedding is:
        length = k_H * k_W * C_in = 3 * 3 * 2 = 18
      c) Each embedding corresponds to:
        E_out → kernel[:, :, :, out]
            |
            V
        kernel[:, :, :, 0] ← E_0
        kernel[:, :, :, 1] ← E_1
        kernel[:, :, :, 2] ← E_2
        kernel[:, :, :, 3] ← E_3

      Each output-channel slice is [k_H, k_W, C_in] in TensorFlow HWIO
      order and is transposed to [C_in, k_H, k_W] for PyTorch OIHW.
            |
            V
        Filter 0 ← E_0
        Filter 1 ← E_1
        Filter 2 ← E_2
        Filter 3 ← E_3
    """

    SPATIAL = 1
    OUTPUT_CHANNEL = 2


@dataclasses.dataclass
class LayerwiseModelConfig(ModelConfig):
    """Layerwise model configuration."""

    # -- Feature extractor parameters
    feature_layers: int = 2
    num_features: Optional[int] = None
    nonlinear_feature: bool = False
    shared_feature_extractor: str = ""
    shared_input_dim: int = 3
    shared_features_dim: int = 32
    shared_feature_extractor_padding: str = "valid"
    label_smoothing: float = 0.0
    number_of_trained_cnn_layers: int = 0
    # By default, the logits feature extractor is identical to the convolutional
    # layer feature extractor (typically, based on one or two convolutions applied
    # to the previous activations).
    logits_feature_extractor: str = ""
    number_of_trained_resnet_blocks: int = 0
    # -- Transformer parameters
    query_key_dim_frac: float = 1.0
    value_dim_frac: float = 1.0
    internal_dim_frac: float = 1.0
    num_layers: int = 3
    heads: int = 1
    kernel_size: int = 3
    stride: int = 2
    dropout_rate: float = 0.1
    weight_allocation: WeightAllocation = WeightAllocation.SPATIAL
    generate_bn: bool = False
    generate_bias: bool = False
    generate_last_layer_bias: bool = False
    generator: str = "joint"
    skip_last_nonlinearity: bool = False
    l2_reg_weight: Optional[float] = None
    shared_head_weight: float = 0.0
    use_shared_head: bool = False

    # -- Additional weight generation parameters

    # If set, free variables (like BatchNorm beta and gamma) are not shared
    # between the CNN generating the weights and CNN computing the final
    # predictions.
    separate_bn_vars: bool = False
    # Use each episode's Support statistics for generated CNN and shared-FE
    # BatchNorm in both train and eval modes; no cross-task running statistics.
    support_conditioned_bn: bool = False
    train_heads: bool = False
    max_prob_remove_unlabeled: float = 0
    max_prob_remove_labeled: float = 0

    # -- Darkflow dataset parameters
    use_darkflow: bool = True

    # -- Variable prototype parameters
    use_variable_proto: bool = True
    use_prior_proto: bool = True
    use_l_mask: bool = True
    use_class_specific: bool = True
    prototype_shape: tuple[int, int, int, int] = (0, 0, 0, 0)
    prototype_class_identity: torch.Tensor = torch.zeros(0, 0)
    prototype_ids_per_class: dict[int, list[int]] = dataclasses.field(
        default_factory=dict
    )
    proto_layer_rf_info: dict[str, float] = dataclasses.field(default_factory=dict)
    prototype_activation_func: Union[
        Literal["log", "linear"],
        Callable[..., torch.Tensor],
    ] = "log"

    def __post_init__(self):
        if self.flows_shape is None:
            self.flows_shape = (1, 1)
        elif isinstance(self.flows_shape, int):
            self.flows_shape = (self.flows_shape, self.flows_shape)
        elif isinstance(self.flows_shape, (list, tuple)):
            if len(self.flows_shape) == 1:
                self.flows_shape = (self.flows_shape[0], self.flows_shape[0])
            elif len(self.flows_shape) >= 2:
                self.flows_shape = (self.flows_shape[0], self.flows_shape[1])
            else:
                raise ValueError(
                    f"flows_shape list/tuple must have length 1, 2 or 3+, "
                    f"got {len(self.flows_shape)}: {self.flows_shape!r}"
                )
        else:
            raise TypeError(
                f"`flows_shape` must be int, list or tuple, got {type(self.flows_shape).__name__}"
            )


@dataclasses.dataclass
class DatasetSamples:
    """Dataset samples."""

    transformer_samples: torch.Tensor  # Support set
    transformer_labels: torch.Tensor
    cnn_samples: torch.Tensor  # Query set
    cnn_labels: torch.Tensor
    transformer_real_classes: Optional[torch.Tensor] = None
    cnn_real_classes: Optional[torch.Tensor] = None
    transformer_masks: Optional[torch.Tensor] = None
    real_class_min: Optional[int] = None
    real_class_max: Optional[int] = None

    def to(self, device: torch.device):
        # `vars(self)` -> `self.__dict__`
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))
        return self


def get_cnn_activation(
    config: LayerwiseModelConfig,
) -> Callable[[torch.Tensor], torch.Tensor]:
    if config.cnn_activation == "relu":
        return F.relu
    elif config.cnn_activation == "lrelu":
        # This `negative_slope` value is used in the HowToTrainYourMAML code
        return functools.partial(F.leaky_relu, negative_slope=0.01)
    else:
        raise ValueError(f"Unknown CNN nonlinearity {config.cnn_activation}.")


def get_transformer_activation(
    config: LayerwiseModelConfig,
) -> Callable[[torch.Tensor], torch.Tensor]:
    if config.transformer_activation == "softmax":
        # Note: PyTorch's `softmax` requires specifying dimensions
        return lambda x: F.softmax(x, dim=-1)
    elif config.transformer_activation == "sigmoid":
        return torch.sigmoid
    else:
        raise ValueError(
            f"Unknown Transformer nonlinearity {config.transformer_activation}."
        )
