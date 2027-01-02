"""Training library and binary."""

import json
import random
from pathlib import Path

from typing import Optional

from absl import logging
import numpy as np
import torch
import torch.nn.functional as F

from hypertor.core import common_ht
from hypertor.core.common_ht import LayerwiseModelConfig, DatasetConfig
from hypertor.core import datasets
from hypertor.core import util


def _make_augmentation_config(data_config: DatasetConfig, num_labels: int):
    """Returns dataset augmentation configuration."""
    random_config = datasets.RandomizedAugmentationConfig(
        smooth_probability=data_config.smooth_probability,
        negate_probability=data_config.negate_probability,
        rotate_by_90=data_config.rotate_by_90,
    )
    if data_config.per_label_augmentation:
        return datasets.AugmentationConfig(
            children=[
                datasets.AugmentationConfig(random_config=random_config)
                for _ in range(num_labels)
            ]
        )
    else:
        return datasets.AugmentationConfig(random_config=random_config)


OMNIGLOT_NUM_CLASSES = 1623
OMNIGLOT_SAMPLES_PER_CLASS = 20


def _omniglot_cache_root(cache_path: str) -> tuple[Path, Path]:
    """Resolve the directory and canonical NumPy cache path."""
    if cache_path:
        supplied = Path(cache_path).expanduser()
        if supplied.suffix.lower() == ".npy":
            return supplied.parent, supplied
        return supplied, supplied / "omniglot.npy"
    root = Path("data/omniglot").resolve()
    return root, root / "omniglot.npy"


def _omniglot_array_to_dict(array: np.ndarray) -> dict[int, np.ndarray]:
    """Convert the upstream [class, example, H, W, (C)] cache to class arrays."""
    data = np.asarray(array)
    if data.dtype == object:
        data = np.stack([np.asarray(item) for item in data], axis=0)
    if data.ndim == 5:
        if data.shape[-1] == 1:
            data = data[..., 0]
        elif data.shape[2] == 1:
            data = data[:, :, 0]
        else:
            raise ValueError(
                "Omniglot cache must be grayscale [classes, samples, H, W] "
                f"or [classes, samples, H, W, 1], got {data.shape}"
            )
    if data.ndim != 4:
        raise ValueError(
            "Omniglot cache must have shape [classes, samples, H, W], "
            f"got {data.shape}"
        )
    if data.shape[0] < 2 or data.shape[1] < 2 or min(data.shape[-2:]) < 16:
        raise ValueError(f"Invalid Omniglot cache shape: {data.shape}")

    # Match the Google Research cache loader: boolean images are expanded to
    # 0/255 uint8 pixels before the shared /128 - 1 normalization below.
    if data.dtype == np.bool_:
        data = data.astype(np.uint8) * 255
    elif np.issubdtype(data.dtype, np.floating):
        if data.size and float(np.nanmin(data)) < 0.0:
            # Accept already normalized [-1, 1] caches by converting back to
            # the raw pixel scale; the common input path normalizes exactly once.
            data = np.rint((np.clip(data, -1.0, 1.0) + 1.0) * 128.0)
        elif data.size and float(np.nanmax(data)) <= 1.0:
            data = np.rint(np.clip(data, 0.0, 1.0) * 255.0)
        data = np.nan_to_num(data, nan=0.0, posinf=255.0, neginf=0.0)
        data = np.clip(data, 0, 255).astype(np.uint8)
    else:
        if data.size and np.issubdtype(data.dtype, np.integer):
            minimum, maximum = int(data.min()), int(data.max())
            if minimum < 0 and maximum <= 1:
                data = np.rint((np.clip(data, -1, 1) + 1) * 128)
            elif minimum >= 0 and maximum <= 1:
                data = data.astype(np.uint8) * 255
        data = np.clip(data, 0, 255).astype(np.uint8, copy=False)

    return {label: data[label] for label in range(data.shape[0])}


def _load_omniglot_from_torchvision(root: Path) -> dict[int, np.ndarray]:
    """Download the two official Omniglot splits and combine their classes."""
    from torchvision.datasets import Omniglot

    array: np.ndarray | None = None
    class_offset = 0
    sources = []
    for background in (True, False):
        split_name = "background" if background else "evaluation"
        dataset = Omniglot(
            root=str(root),
            background=background,
            download=True,
        )
        grouped: dict[int, list[np.ndarray]] = {}
        completed: set[int] = set()
        seen_labels: set[int] = set()
        for image, target in dataset:
            label = int(target)
            pixels = np.asarray(image.convert("L"), dtype=np.uint8)
            if pixels.ndim != 2:
                raise ValueError(
                    f"Omniglot images must be grayscale HW arrays, got {pixels.shape}"
                )
            if array is None:
                array = np.empty(
                    (OMNIGLOT_NUM_CLASSES, OMNIGLOT_SAMPLES_PER_CLASS, *pixels.shape),
                    dtype=np.uint8,
                )
            elif tuple(pixels.shape) != tuple(array.shape[-2:]):
                raise ValueError(
                    f"Omniglot image size changed between samples: {pixels.shape} "
                    f"vs {array.shape[-2:]}"
                )
            if label in completed:
                raise ValueError(
                    f"Omniglot {split_name} class {label} has more than "
                    f"{OMNIGLOT_SAMPLES_PER_CLASS} images"
                )
            if class_offset + label >= OMNIGLOT_NUM_CLASSES:
                raise ValueError(
                    f"Omniglot {split_name} class ID {label} exceeds the "
                    f"expected {OMNIGLOT_NUM_CLASSES}-class dataset"
                )
            seen_labels.add(label)
            samples = grouped.setdefault(label, [])
            samples.append(pixels)
            if len(samples) == OMNIGLOT_SAMPLES_PER_CLASS:
                assert array is not None
                array[class_offset + label] = np.stack(samples, axis=0)
                completed.add(label)
                del grouped[label]

        class_count = len(seen_labels)
        if seen_labels != set(range(class_count)):
            raise ValueError(
                f"Omniglot {split_name} labels are not contiguous from zero: "
                f"{sorted(seen_labels)[:8]}..."
            )
        if grouped or completed != seen_labels:
            incomplete = {
                label: len(samples) for label, samples in grouped.items()
            }
            raise ValueError(
                f"Omniglot {split_name} has incomplete classes: {incomplete}"
            )
        class_offset += class_count
        sources.append({"split": split_name, "classes": class_count})

    if class_offset != OMNIGLOT_NUM_CLASSES or array is None:
        raise ValueError(
            f"Expected {OMNIGLOT_NUM_CLASSES} Omniglot classes, got {class_offset}"
        )
    root.mkdir(parents=True, exist_ok=True)
    cache_file = root / "omniglot.npy"
    np.save(cache_file, array, allow_pickle=False)
    metadata = {
        "dataset": "omniglot",
        "source": "torchvision.datasets.Omniglot",
        "class_order": "background_then_evaluation; torchvision character order within each split",
        "classes": int(array.shape[0]),
        "samples_per_class": int(array.shape[1]),
        "image_shape": list(array.shape[2:]),
        "dtype": str(array.dtype),
        "source_splits": sources,
        "cache_file": str(cache_file),
    }
    split_metadata = {
        "train": [0, 1149],
        "validation": [1150, 1199],
        "test": [1200, 1622],
    }
    if OMNIGLOT_NUM_CLASSES == 1623:
        metadata["label_splits"] = split_metadata
    else:
        metadata["expected_label_splits"] = split_metadata
    (root / "omniglot_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logging.info(
        "[OMNIGLOT CACHE] downloaded and cached %d classes x %d images, "
        "shape=%s at %s",
        array.shape[0],
        array.shape[1],
        array.shape[2:],
        cache_file,
    )
    return _omniglot_array_to_dict(array)


def _load_omniglot_cache(data_config: DatasetConfig) -> dict[int, np.ndarray]:
    """Load an upstream-compatible Omniglot NumPy cache or download it."""
    root, cache_file = _omniglot_cache_root(data_config.cache_path)
    if cache_file.is_file():
        logging.info("[OMNIGLOT CACHE] loading %s", cache_file)
        arrays = _omniglot_array_to_dict(np.load(cache_file, allow_pickle=False))
        metadata_path = root / "omniglot_metadata.json"
        if not metadata_path.is_file():
            sample_shapes = [
                list(shape)
                for shape in sorted(
                    {tuple(np.asarray(rows).shape[1:]) for rows in arrays.values()}
                )
            ]
            metadata = {
                "dataset": "omniglot",
                "source": "provided_numpy_cache",
                "class_order": "provided cache; assumed to use the upstream HyperTransformer label order",
                "classes": len(arrays),
                "samples_per_class": sorted({len(rows) for rows in arrays.values()}),
                "image_shapes": sample_shapes,
                "dtype": str(next(iter(arrays.values())).dtype),
                "cache_file": str(cache_file),
                "expected_label_splits": {
                    "train": [0, 1149],
                    "validation": [1150, 1199],
                    "test": [1200, 1622],
                },
            }
            if len(arrays) == OMNIGLOT_NUM_CLASSES:
                metadata["label_splits"] = metadata.pop("expected_label_splits")
            root.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return arrays

    # Also accept the folder-of-NPY cache layout used by the original TF code.
    legacy_folder = root / "omniglot"
    if legacy_folder.is_dir():
        output: dict[int, np.ndarray] = {}
        for path in sorted(legacy_folder.iterdir()):
            if path.suffix.lower() != ".npy":
                continue
            records = np.load(path, allow_pickle=True)
            for record in records:
                output[len(output)] = _omniglot_array_to_dict(
                    np.asarray(record)[None, ...]
                )[0]
        if output:
            logging.info(
                "[OMNIGLOT CACHE] loaded %d classes from %s",
                len(output),
                legacy_folder,
            )
            return output

    logging.info(
        "[OMNIGLOT CACHE] %s not found; downloading official background and "
        "evaluation images with torchvision",
        cache_file,
    )
    return _load_omniglot_from_torchvision(root)

def _resize(samples: torch.Tensor, flows_shape: tuple[int, int]) -> torch.Tensor:
    """Resize batched samples without confusing short flows with channels-last.

    Dataset helpers pass either [B,H,W], [B,C,H,W] or [B,H,W,C].  PCAP flows
    use BCHW [B,1,3,T], including when T is <= 4.
    """
    flows_shape = tuple(map(int, flows_shape))
    if samples.dim() == 2:  # one HW sample
        samples = samples.unsqueeze(0).unsqueeze(0)
    elif samples.dim() == 3:  # batch of grayscale HW samples
        samples = samples.unsqueeze(1)
    elif samples.dim() == 4:
        is_flow_bchw = (
            samples.shape[1] in (1, 3, 4)
            and samples.shape[2] == flows_shape[0]
        )
        if not is_flow_bchw and samples.shape[-1] in (1, 3, 4):  # BHWC
            samples = samples.permute(0, 3, 1, 2)
    else:
        raise ValueError(
            f"Expected HW, BHW, BCHW or BHWC samples, got {tuple(samples.shape)}"
        )

    return F.interpolate(
        samples,
        size=flows_shape,
        mode="bilinear",
        align_corners=False,
    )


def _normalize_dataset_samples(
    samples: torch.Tensor, data_config: DatasetConfig
) -> torch.Tensor:
    """Apply dataset-specific input scaling after resizing."""
    if data_config.dataset_name.lower() == "omniglot":
        # Matches the official HyperTransformer TF pipeline: image / 128 - 1.
        return samples.float().div(128.0).sub(1.0)
    return samples

def _make_dataset_helper_unbalanced(
    numpy_arr: dict[int, np.ndarray],
    batch_size: int,
    flows_shape: tuple[int, int],
    num_labels: int,
    data_config: DatasetConfig,
    always_same_labels=False,
) -> datasets.SupervisedSample:
    """Helper function for creating a dataset."""
    config = _make_augmentation_config(data_config=data_config, num_labels=num_labels)

    gen = datasets.TaskGenerator(
        data_config,
        numpy_arr,
        num_labels=num_labels,
        use_label_subset=data_config.use_label_subset,
        always_same_labels=always_same_labels,
    )
    config.randomize()
    samples, labels, classes = gen.get_batch(
        batch_size=batch_size,
        config=config,
        num_unlabeled_per_class=data_config.num_unlabeled_per_class,
    )

    if flows_shape is not None and tuple(samples.shape[-2:]) != tuple(flows_shape):
        samples = _resize(samples, flows_shape)
    samples = _normalize_dataset_samples(samples, data_config)

    sample: datasets.SupervisedSample = (samples, labels, classes)
    return sample


def _make_dataset_helper_balanced(
    numpy_arr: dict[int, np.ndarray],
    batch_sizes: list[int | dict[int, int]],
    num_unlabeled_per_class: list[int],
    flows_shape,
    num_labels: int,
    data_config: DatasetConfig,
    always_same_labels=False,
) -> list[datasets.SupervisedSample]:
    """Helper function for creating a balanced dataset."""
    config = _make_augmentation_config(data_config=data_config, num_labels=num_labels)

    gen = datasets.TaskGenerator(
        data_config,
        numpy_arr,
        num_labels=num_labels,
        use_label_subset=data_config.use_label_subset,
        always_same_labels=always_same_labels,
    )
    config.randomize()
    samples_labels = gen.get_batches(
        batch_sizes=batch_sizes,
        config=config,
        num_unlabeled_per_class=num_unlabeled_per_class,
    )
    output: list[datasets.SupervisedSample] = []
    for samples, labels, classes in samples_labels:
        if flows_shape is not None and tuple(samples.shape[-2:]) != tuple(flows_shape):
            samples = _resize(samples, flows_shape)
        samples = _normalize_dataset_samples(samples, data_config)

        output.append((samples, labels, classes))

    return output


def _get_class_bounds(data_config: DatasetConfig):
    if data_config.use_label_subset is None or callable(data_config.use_label_subset):
        return None, None
    return min(data_config.use_label_subset), max(data_config.use_label_subset)


def _make_dataset_unbalanced(
    numpy_arr: dict[int, np.ndarray],
    model_config: LayerwiseModelConfig,
    data_config: DatasetConfig,
    shuffle_labels=True,
):
    """Creates data for Transformer and CNN.

    Arguments:
      model_config: Model configuration.
      data_config: Dataset configuration.
      shuffle_labels: True if should subsample random labels from
          `data_config.use_label_subset` for each new mini-dataset.

    Returns:
      `DatasetSamples` structure containing Transformer and CNN samples.
    """
    batch_size = model_config.num_transformer_samples
    batch_size += model_config.num_cnn_samples

    assert len(model_config.flows_shape) == 2
    sample = _make_dataset_helper_unbalanced(
        numpy_arr=numpy_arr,
        batch_size=batch_size,
        flows_shape=model_config.flows_shape,
        num_labels=model_config.num_labels,
        data_config=data_config,
        always_same_labels=not shuffle_labels,
    )
    samples, labels, classes = sample

    num_transformer_samples = model_config.num_transformer_samples
    transformer_samples = samples[:num_transformer_samples]
    if len(transformer_samples.shape) == 3:
        transformer_samples = transformer_samples.unsqueeze(dim=-3)
    cnn_samples = samples[num_transformer_samples:]
    if len(cnn_samples.shape) == 3:
        cnn_samples = cnn_samples.unsqueeze(dim=-3)

    real_class_min, real_class_max = _get_class_bounds(data_config)

    return common_ht.DatasetSamples(
        transformer_samples=transformer_samples,
        transformer_labels=labels[:num_transformer_samples],
        transformer_real_classes=classes[:num_transformer_samples],
        cnn_samples=cnn_samples,
        cnn_labels=labels[num_transformer_samples:],
        cnn_real_classes=classes[num_transformer_samples:],
        real_class_min=real_class_min,
        real_class_max=real_class_max,
    )


def _make_dataset_balanced(
    numpy_arr: dict[int, np.ndarray],
    model_config: LayerwiseModelConfig,
    data_config: DatasetConfig,
    shuffle_labels: bool = True,
):
    """Creates data for Transformer and CNN.

    Arguments:
      model_config: Model configuration.
      data_config: Dataset configuration.
      shuffle_labels: True if should subsample random labels from
          `data_config.use_label_subset` for each new mini-dataset.

    Returns:
      `DatasetSamples` structure containing Transformer and CNN samples.
    """
    batch_sizes = [
        data_config.pcap_support_per_class
        if data_config.pcap_support_per_class is not None
        else model_config.num_transformer_samples,
        data_config.pcap_query_per_class
        if data_config.pcap_query_per_class is not None
        else model_config.num_cnn_samples,
    ]
    # Removing labels only from the Transformer batch.
    num_unlabeled_per_class = [data_config.num_unlabeled_per_class, 0]

    batches = _make_dataset_helper_balanced(
        numpy_arr=numpy_arr,
        batch_sizes=batch_sizes,
        num_unlabeled_per_class=num_unlabeled_per_class,
        flows_shape=model_config.flows_shape,
        num_labels=model_config.num_labels,
        data_config=data_config,
        always_same_labels=not shuffle_labels,
    )

    transformer_samples, transformer_labels, transformer_classes = batches[0]
    cnn_samples, cnn_labels, cnn_classes = batches[1]

    # BCHW
    if len(transformer_samples.shape) == 3:
        transformer_samples = transformer_samples.unsqueeze(dim=-3)
    if len(cnn_samples.shape) == 3:
        cnn_samples = cnn_samples.unsqueeze(dim=-3)

    real_class_min, real_class_max = _get_class_bounds(data_config)

    return common_ht.DatasetSamples(
        transformer_samples=transformer_samples,
        transformer_labels=transformer_labels,
        transformer_real_classes=transformer_classes,
        cnn_samples=cnn_samples,
        cnn_labels=cnn_labels,
        cnn_real_classes=cnn_classes,
        real_class_min=real_class_min,
        real_class_max=real_class_max,
    )


def make_dataset(
    numpy_arr: dict[int, np.ndarray],
    model_config: LayerwiseModelConfig,
    data_config: DatasetConfig,
    **kwargs,
):
    """Makes dataset given dataset and model configuration.

    1) Balanced:
       The number of samples for each category in each batch is the same (or as much as possible the same), and within the batch, they are clearly organized by "category".

       e.g.
          Transformer: [0,1,2,3,4, ...]
          CNN: [0,1,2,3,4, ...]

    2) Unbalanced:
       In a batch, only the total number of samples is guaranteed, and the occurrence frequency of each category is not guaranteed to be consistent.

       e.g.
          Transformer: [0, 0, 0, 1, 1, 3]
          CNN: [2, 2, 2, 4, 4]
    """

    if getattr(data_config, "pcap_path", ""):
        from hypertor.core.pcap_cache import validate_episode

        validate_episode(data_config, model_config, numpy_arr)

    classwise_episode = (
        data_config.pcap_support_per_class is not None
        or data_config.pcap_query_per_class is not None
    )
    if (data_config.pcap_support_per_class is None) != (
        data_config.pcap_query_per_class is None
    ):
        raise ValueError(
            "Adaptive PCAP episodes require both per-class Support and Query maps"
        )

    if data_config.balanced_batches or classwise_episode:
        # Classwise PCAP plans must be sampled as two separate batches even
        # when the legacy balanced_batches flag is false.
        dataset_maker = _make_dataset_balanced
    else:
        dataset_maker = _make_dataset_unbalanced

    return dataset_maker(
        numpy_arr=numpy_arr,
        model_config=model_config,
        data_config=data_config,
        **kwargs,
    )


def make_numpy_array(
    data_config: DatasetConfig,
    batch_size: int,
    flows_shape: tuple[int, int],
) -> dict[int, np.ndarray]:
    """Makes a NumPy array for given dataset configuration.

    Returns:
       Dictionary mapping labels to tensors containing all samples (num_samples_per_label, C, H, W).

       Dict[int, np.ndarray]:
         int -> all_classes
         np.ndarray -> [all_samples, C, H, W]
    """
    if data_config.dataset_name.lower() == "omniglot":
        if getattr(data_config, "pcap_path", ""):
            raise ValueError("Omniglot uses image files/NumPy cache, not --data_pcap_dir")
        output = _load_omniglot_cache(data_config)
    else:
        if not getattr(data_config, "pcap_path", ""):
            raise ValueError(
                f"Traffic dataset {data_config.dataset_name!r} requires a raw "
                "PCAP directory. Set --data_pcap_dir; DarkFlow is the only "
                "supported flow extractor/cache backend. Legacy .npy flow "
                "caches are intentionally not loaded."
            )
        from hypertor.core.pcap_cache import load_pcap_dataset

        output = load_pcap_dataset(data_config, flows_shape)
    if data_config.dataset_name.lower() == "omniglot":
        sample_counts = {int(len(rows)) for rows in output.values()}
        if sample_counts != {OMNIGLOT_SAMPLES_PER_CLASS}:
            raise ValueError(
                "Omniglot expects exactly "
                f"{OMNIGLOT_SAMPLES_PER_CLASS} images per class, "
                f"got {sorted(sample_counts)}"
            )
        required = data_config.use_label_subset
        if required and not callable(required):
            missing = [int(label) for label in required if int(label) not in output]
            if missing:
                raise ValueError(
                    f"Omniglot cache has {len(output)} classes but the requested "
                    f"label range includes missing class IDs: {missing[:8]}"
                )
        logging.info(
            "[OMNIGLOT DATA] classes=%d samples_per_class=%s image_shape=%s "
            "cache_root=%s",
            len(output),
            sorted({int(len(rows)) for rows in output.values()}),
            sorted({tuple(np.asarray(rows).shape[1:]) for rows in output.values()}),
            data_config.cache_path or "data/omniglot",
        )
    if not data_config.pcap_path and data_config.shuffle_labels_seed > 0:
        keys = list(output.keys())
        orig_keys = keys[:]
        random.seed(data_config.shuffle_labels_seed)
        random.shuffle(keys)
        output = {orig_keys[i]: output[keys[i]] for i in range(len(keys))}

    return output
