"""Tests for `datasets.py`."""

import pytest
import numpy as np
import torch

from hypertor.core import common_ht
from hypertor.core import datasets
from hypertor.core import train_lib


def _make_data(
    batch_size: int,
    channels: int,
    flows_shape: int,
    num_labels: int,
) -> tuple[common_ht.DatasetConfig, dict[int, np.ndarray]]:
    assert batch_size % num_labels == 0
    repetitions = batch_size // num_labels

    # (batch_size, channels, flows_shape, flows_shape)
    samples = np.zeros(
        (batch_size, channels, flows_shape, flows_shape),
        dtype=np.float32,
    )
    # [0,1,..,num_labels, ..., 0,1,..,num_labels]
    labels = np.array(list(range(num_labels)) * repetitions, dtype=np.int32)
    ds = datasets.HTDataset(samples, labels)

    dataset_info = common_ht.DatasetInfo(
        num_labels=num_labels,
        num_samples_per_label=repetitions,
        transpose_samples=False,
    )
    data_config = common_ht.DatasetConfig(
        dataset_name="dataset",
        ds=ds,
        dataset_info=dataset_info,
    )

    return data_config, datasets.make_numpy_data(
        ds,
        batch_size=batch_size,
        num_labels=num_labels,
        num_samples_per_label=repetitions,
    )


@pytest.fixture(
    params=[
        {
            "batch_size": 4,
            "channels": 1,
            "flows_shape": 16,
            "num_labels": 4,
        },
        {
            "batch_size": 10,
            "channels": 3,
            "flows_shape": 32,
            "num_labels": 5,
        },
        {
            "batch_size": 12,
            "channels": 8,
            "flows_shape": 64,
            "num_labels": 6,
        },
    ]
)
def data_params(request):
    return request.param


def test_make_numpy_data(data_params):
    batch_size = data_params["batch_size"]
    channels = data_params["channels"]
    flows_shape = data_params["flows_shape"]
    num_labels = data_params["num_labels"]

    _, data = _make_data(batch_size, channels, flows_shape, num_labels)

    samples_per_label = batch_size // num_labels
    assert list(data.keys()) == list(range(num_labels))
    for label in range(num_labels):
        assert len(data[label]) == samples_per_label


def test_make_numpy_data_zero_limit_keeps_all_samples():
    samples = np.arange(15, dtype=np.float32).reshape(15, 1, 1, 1)
    labels = np.repeat(np.arange(3, dtype=np.int32), 5)
    ds = datasets.HTDataset(samples, labels)

    data = datasets.make_numpy_data(
        ds,
        batch_size=4,
        num_labels=3,
        num_samples_per_label=0,
        transpose=False,
    )

    assert {label: len(rows) for label, rows in data.items()} == {
        0: 5,
        1: 5,
        2: 5,
    }
    for label in range(3):
        assert np.array_equal(data[label].reshape(-1), np.arange(label * 5, label * 5 + 5))


def test_make_numpy_data_rejects_negative_limit():
    ds = datasets.HTDataset(
        np.zeros((2, 1, 1, 1), dtype=np.float32),
        np.array([0, 1], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="nonnegative"):
        datasets.make_numpy_data(
            ds,
            batch_size=2,
            num_labels=2,
            num_samples_per_label=-1,
            transpose=False,
        )


def test_gen_get_batch(data_params):
    """Tests image and label generation in the `TaskGenerator`."""
    batch_size = data_params["batch_size"]
    channels = data_params["channels"]
    flows_shape = data_params["flows_shape"]
    num_labels = data_params["num_labels"]

    data_config, data = _make_data(batch_size, channels, flows_shape, num_labels)
    gen = datasets.TaskGenerator(data_config, data, num_labels)

    aug_config = datasets.AugmentationConfig(
        random_config=datasets.RandomizedAugmentationConfig(
            smooth_probability=0.0,
        )
    )
    images, labels, classes = gen.get_batch(
        batch_size=batch_size,
        config=aug_config,
    )

    # Checks
    assert isinstance(images, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    assert isinstance(classes, torch.Tensor)

    assert images.shape == (batch_size, channels, flows_shape, flows_shape)
    assert labels.shape == (batch_size,)
    assert classes.shape == (batch_size,)


@pytest.mark.parametrize(
    "config",
    [
        dict(
            smooth_probability=0.0,
            negate_probability=0.0,
        ),
        dict(
            smooth_probability=1.0,
            negate_probability=1.0,
        ),
    ],
)
def test_augmentation(config: dict):
    aug_config = datasets.AugmentationConfig(
        random_config=datasets.RandomizedAugmentationConfig(**config)
    )

    images = torch.ones((4, 1, 8, 8))
    aug_config.randomize()
    out = aug_config.process(images)

    assert out.shape == images.shape
    assert out.dtype == images.dtype


def test_random_rotate_by_90_matches_omniglot_reference(monkeypatch):
    monkeypatch.setattr(datasets.random, "randrange", lambda low, high: 1)
    images = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    aug_config = datasets.AugmentationConfig(
        random_config=datasets.RandomizedAugmentationConfig(
            smooth_probability=0.0,
            negate_probability=0.0,
            rotate_by_90=True,
        )
    )

    aug_config.randomize()
    output = aug_config.process(images)

    torch.testing.assert_close(
        output, torch.rot90(images, k=1, dims=(-2, -1))
    )


def test_traffic_numpy_cache_requires_darkflow_pcap_source(tmp_path):
    legacy_cache = tmp_path / "cicdarknet_2026.npy"
    np.save(legacy_cache, np.zeros((2, 1, 3, 8), dtype=np.float32))
    data_config = common_ht.DatasetConfig(
        dataset_name="cicdarknet",
        cache_path=str(tmp_path),
        use_label_subset=[0, 1],
    )

    with pytest.raises(ValueError, match=r"DarkFlow.*Legacy \.npy flow"):
        train_lib.make_numpy_array(
            data_config, batch_size=2, flows_shape=(3, 8)
        )


def test_adaptive_pcap_maps_use_disjoint_balanced_batches_without_global_flag():
    np.random.seed(7)
    num_flows = 16
    data = {}
    for label in (0, 1):
        rows = np.zeros((num_flows, 1, 3, 8), dtype=np.float32)
        for flow_id in range(num_flows):
            rows[flow_id, :, :, :] = label * 100 + flow_id + 1
        data[label] = rows

    data_config = common_ht.DatasetConfig(
        dataset_name="sc",
        use_label_subset=[0, 1],
        balanced_batches=False,
        pcap_train_fraction=0.8,
        pcap_support_per_class={0: 3, 1: 3},
        pcap_query_per_class={0: 2, 1: 2},
        smooth_probability=0.0,
        negate_probability=0.0,
    )
    model_config = common_ht.LayerwiseModelConfig(
        num_labels=2,
        num_transformer_samples=6,
        num_cnn_samples=4,
        flows_shape=(3, 8),
    )

    batch = train_lib.make_dataset(data, model_config, data_config)

    assert batch.transformer_samples.shape == (6, 1, 3, 8)
    assert batch.cnn_samples.shape == (4, 1, 3, 8)
    for label in (0, 1):
        support_mask = batch.transformer_real_classes == label
        query_mask = batch.cnn_real_classes == label
        assert int(support_mask.sum()) == 3
        assert int(query_mask.sum()) == 2
        support_ids = set(
            batch.transformer_samples[support_mask, 0, 0, 0].tolist()
        )
        query_ids = set(batch.cnn_samples[query_mask, 0, 0, 0].tolist())
        assert support_ids.isdisjoint(query_ids)


def test_resize_keeps_short_packet_sequences_in_bchw_layout():
    samples = torch.arange(2 * 1 * 3 * 4, dtype=torch.float32).reshape(2, 1, 3, 4)
    resized = train_lib._resize(samples, (3, 6))
    assert resized.shape == (2, 1, 3, 6)


def test_unbalanced_pcap_batch_does_not_resize_matching_bchw_shape(monkeypatch):
    np.random.seed(11)
    data = {
        label: np.full((12, 1, 3, 8), label + 1, dtype=np.float32)
        for label in (0, 1)
    }
    data_config = common_ht.DatasetConfig(
        dataset_name="sc",
        use_label_subset=[0, 1],
        balanced_batches=False,
        pcap_train_fraction=0.8,
        smooth_probability=0.0,
        negate_probability=0.0,
    )
    model_config = common_ht.LayerwiseModelConfig(
        num_labels=2,
        num_transformer_samples=4,
        num_cnn_samples=4,
        flows_shape=(3, 8),
    )

    def unexpected_resize(*_args, **_kwargs):
        raise AssertionError("same-shape BCHW Flow tensors must not be resized")

    monkeypatch.setattr(train_lib, "_resize", unexpected_resize)
    batch = train_lib.make_dataset(data, model_config, data_config)
    assert batch.transformer_samples.shape == (4, 1, 3, 8)
    assert batch.cnn_samples.shape == (4, 1, 3, 8)


def test_resize_treats_three_dimensional_input_as_batch_of_grayscale_flows():
    samples = torch.arange(3 * 3 * 4, dtype=torch.float32).reshape(3, 3, 4)
    resized = train_lib._resize(samples, (3, 6))
    assert resized.shape == (3, 1, 3, 6)
