"""Task generator using basic datasets."""

import dataclasses
import functools
import random
import math

from typing import Any, Callable, Generator, Optional, Tuple, Union, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from hypertor.core import common_ht

DatasetInfo = common_ht.DatasetInfo

UseLabelSubset = Union[list[int], Callable[[], list[int]]]
LabelGenerator = Generator[Tuple[int | np.ndarray, int], None, None]
SupervisedSamplesNumpy = Tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
]
SupervisedSample = Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


@dataclasses.dataclass
class RandomizedAugmentationConfig:
    """Specification of random augmentations applied to the samples."""

    smooth_probability: float = 0.0
    negate_probability: float = 0.0
    rotate_by_90: bool = False


@dataclasses.dataclass
class _RandomValue:
    value: Optional[float | int | bool] = None

    def assign_bool(self, prob: float):
        self.value = random.random() < prob

    def assign_int(self, low: int, high: int):
        self.value = random.randrange(low, high)


@dataclasses.dataclass
class AugmentationConfig:
    """Configuration of the sample augmentation generator.

        TF1:                    PyTorch:
    +----------------+      +----------------+
    | randomize_op() | ---> | randomize()    |  ← Step-level randomization
    +----------------+      +----------------+
            |                       |
            v                       v
    +-----------------+     +-----------------+
    | process(samples)| --> | process(samples)|  ← Read the random state
    +-----------------+     +-----------------+
            |                       |
       output samples          output samples
    """

    random_config: Optional[RandomizedAugmentationConfig] = None

    smooth: _RandomValue = dataclasses.field(default_factory=_RandomValue)
    negate: _RandomValue = dataclasses.field(default_factory=_RandomValue)
    rotate_by_90: _RandomValue = dataclasses.field(default_factory=_RandomValue)

    children: list["AugmentationConfig"] = dataclasses.field(default_factory=list)

    def __post_init__(self):
        if self.children:
            return

        for name in ["smooth", "negate"]:
            attr = getattr(self, name)
            if attr.value is None:
                attr.value = False  # Default bool: False
        if self.rotate_by_90.value is None:
            self.rotate_by_90.value = 0  # No rotation until randomized.

    def randomize(self):
        if self.children:
            for child in self.children:
                child.randomize()
            return

        if self.random_config is None:
            return

        cfg = self.random_config

        self.smooth.assign_bool(cfg.smooth_probability)
        self.negate.assign_bool(cfg.negate_probability)
        if cfg.rotate_by_90:
            self.rotate_by_90.assign_int(0, 4)
        else:
            self.rotate_by_90.value = 0

    def _build_transform(self) -> Callable[[torch.Tensor], torch.Tensor]:
        cfg = self.random_config
        if cfg is None:
            return torch.nn.Identity()

        smooth = cfg.smooth_probability > 0.0 and self.smooth.value
        negate = cfg.negate_probability > 0.0 and self.negate.value
        rotation = int(self.rotate_by_90.value or 0) if cfg.rotate_by_90 else 0
        if not (smooth or negate or rotation):
            return torch.nn.Identity()

        transforms: list[Callable[[torch.Tensor], torch.Tensor]] = []
        if smooth:
            transforms.append(T.GaussianBlur(kernel_size=3))
        if negate:
            transforms.append(T.RandomInvert(p=1.0))
        if rotation:
            transforms.append(
                lambda image, k=rotation: torch.rot90(image, k=k, dims=(-2, -1))
            )

        return T.Compose(transforms)

    def process(
        self,
        samples: Union[torch.Tensor, np.ndarray],
        index: Optional[int] = None,
        augment_individually: bool = False,
    ) -> torch.Tensor:
        """
        samples: [B, C, H, W]

        Return:
           [B, C, H, W]
        """
        if index is not None:
            return self.children[index].process(
                samples,
                augment_individually=augment_individually,
            )

        if isinstance(samples, torch.Tensor):
            ss = samples
        else:
            ss = torch.from_numpy(samples)

        # BCHW
        out = []
        if augment_individually:
            for s in ss:
                self.randomize()
                self.transform = self._build_transform()
                out.append(self.transform(s))
        else:
            self.transform = self._build_transform()
            for s in ss:
                out.append(self.transform(s))

        return torch.stack(out)


@dataclasses.dataclass
class TaskGenerator:
    """Task generator using a dictionary of NumPy arrays as input."""

    def __init__(
        self,
        data_config: common_ht.DatasetConfig,
        data: dict[Any, np.ndarray],
        num_labels: int,
        always_same_labels=False,
        use_label_subset: Optional[UseLabelSubset] = None,
    ):
        self.data_config = data_config
        self.data = data
        self.num_labels = num_labels
        self.always_same_labels = always_same_labels

        if use_label_subset is not None:
            self.use_labels: UseLabelSubset = use_label_subset
        else:
            self.use_labels: UseLabelSubset = list(self.data.keys())

    def _sample_random_labels(
        self,
        labels: list[int],
        batch_size: int | dict[int, int],
        same_labels: Optional[bool] = None,
    ) -> LabelGenerator:
        """Generator producing random labels and corr. numbers of samples."""
        if same_labels is None:
            same_labels = self.always_same_labels

        if same_labels:
            chosen_labels = labels[: self.num_labels]
        else:
            chosen_labels = np.random.choice(
                labels, size=self.num_labels, replace=False
            )

        if isinstance(batch_size, dict):
            for label in chosen_labels:
                count = batch_size.get(label, batch_size.get(int(label)))
                if count is None or int(count) < 1:
                    raise ValueError(
                        f"No positive per-class episode count configured for class {label}"
                    )
                yield label, int(count)
            return

        samples_per_label = batch_size // self.num_labels
        labels_with_extra = batch_size % self.num_labels
        for i, label in enumerate(chosen_labels):
            pick = samples_per_label
            if i < labels_with_extra:
                pick += 1
            yield label, pick

    def _sample_views(self, label, indices):
        rows = self.data[label][indices].copy()
        clean = getattr(self.data_config, "clean_views", None)
        augmented = getattr(self.data_config, "augmented_views", None)
        if clean is not None:
            clean_mask = np.random.random(len(indices)) < 0.5
            rows[clean_mask] = clean[label][indices[clean_mask]]
            if augmented is not None:
                bank = np.asarray(augmented[label])
                if (
                    bank.ndim != rows.ndim + 1
                    or bank.shape[0] != len(self.data[label])
                    or bank.shape[1] < 1
                    or bank.shape[2:] != rows.shape[1:]
                ):
                    raise ValueError(
                        f"class {label}: invalid aligned augmented-view bank "
                        f"{bank.shape}; expected [N,V,"
                        f"{','.join(map(str, rows.shape[1:]))}]"
                    )
                augmented_mask = ~clean_mask
                if np.any(augmented_mask):
                    variants = np.random.randint(
                        bank.shape[1], size=int(np.count_nonzero(augmented_mask))
                    )
                    rows[augmented_mask] = bank[
                        indices[augmented_mask], variants
                    ]
        elif augmented is not None:
            raise ValueError(
                "augmented_views require aligned clean_views for 50:50 sampling"
            )
        return rows

    def _samples_labels(
        self,
        label_generator: Callable[[], LabelGenerator],
        unlabeled: int = 0,
    ) -> SupervisedSamplesNumpy:
        """Produces labels and samples from the label generator."""
        samples, labels, classes = [], [], []
        consecutive_label = 0
        for label, num_samples in label_generator():
            sample = self.data[label]
            chosen = np.random.choice(
                range(sample.shape[0]),
                size=num_samples,
                replace=False,
            )
            samples.append(self._sample_views(label, chosen))
            chosen_labels = np.array([consecutive_label] * num_samples)
            remove_label = [(i < unlabeled) for i in range(num_samples)]
            # One additional class is reserved for "no label" class
            chosen_labels[remove_label] = self.num_labels
            classes.append(np.array([label] * num_samples))
            labels.append(chosen_labels)
            consecutive_label += 1
        return samples, labels, classes

    def _make_semisupervised_samples(
        self,
        batch_sizes: list[int | dict[int, int]],
        num_unlabeled_per_class: list[int],
    ) -> list[SupervisedSamplesNumpy]:
        """Helper function for creating multiple semi-supervised samples."""
        output = []
        use_labels = self.use_labels
        if callable(use_labels):
            use_labels = use_labels()
        if not self.always_same_labels:
            # Copying to avoid changing the original list
            use_labels = use_labels[:]  # type: ignore
            np.random.shuffle(use_labels)

        if self.data_config.pcap_train_fraction and len(batch_sizes) > 1:
            # Draw one set of distinct rows per class, then partition it into
            # support and query. Independent draws can reuse support as query.
            plans = [
                list(self._sample_random_labels(use_labels, size, same_labels=True))
                for size in batch_sizes
            ]
            output = [([], [], []) for _ in plans]
            for c, (label, _) in enumerate(plans[0]):
                sizes = [plan[c][1] for plan in plans]
                indices = np.random.choice(
                    len(self.data[label]), sum(sizes), replace=False
                )
                offset = 0
                for (samples, labels, classes), size, unlabeled in zip(
                    output, sizes, num_unlabeled_per_class
                ):
                    samples.append(self._sample_views(label, indices[offset : offset + size]))
                    y = np.full(size, c)
                    y[:unlabeled] = self.num_labels
                    labels.append(y)
                    classes.append(np.full(size, label))
                    offset += size

            return output

        for batch_size, unlabeled in zip(batch_sizes, num_unlabeled_per_class):
            # Using the same labelset in all batches.
            label_generator = functools.partial(
                self._sample_random_labels,
                use_labels,
                batch_size,
                same_labels=True,
            )
            output.append(self._samples_labels(label_generator, unlabeled))

        return output

    def _make_semisupervised_batches(
        self,
        batch_sizes: list[int | dict[int, int]],
        num_unlabeled_per_class: list[int],
    ) -> Tuple[np.ndarray, ...]:
        """Creates batches of semi-supervised samples."""
        batches = self._make_semisupervised_samples(
            batch_sizes, num_unlabeled_per_class
        )
        output = []
        for samples, labels, classes in batches:
            output.extend([sample_mat.astype(np.float32) for sample_mat in samples])
            output.extend([label_mat.astype(np.int32) for label_mat in labels])
            output.extend([class_mat.astype(np.int32) for class_mat in classes])
        return tuple(output)

    def _make_supervised_batch(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Creates a batch of supervised samples."""
        batches = self._make_semisupervised_samples([batch_size], [0])
        samples, labels, classes = batches[0]
        labels = np.concatenate(labels, axis=0).astype(np.int32)
        samples = np.concatenate(samples, axis=0).astype(np.float32)
        classes = np.concatenate(classes, axis=0).astype(np.int32)
        return samples, labels, classes

    def get_batches(
        self,
        batch_sizes: list[int],
        config: AugmentationConfig,
        num_unlabeled_per_class: list[int],
    ) -> list[SupervisedSample]:
        """Generator producing multiple separate balanced batches of data.

        Arguments:
           batch_sizes: A list of batch sizes for all batches.
           config: Augmentation configuration.
           num_unlabeled_per_class: A list of integers indicating a number of
            "unlabeled" samples per class for each batch.

        Returns:
           A list of (samples, labels) pairs produced for each output batch.
           [
              (sample_1, labels_1, classes_1),
              (sample_2, labels_2, classes_2),
              ...
           ]
        """
        # Returned array is:
        #   output = [
        #       # batch 1
        #       sample_1, sample_2, ..., sample_num_labels,
        #       label_1, label_2, ..., label_num_labels,
        #       class_1, class_2, ..., class_num_labels,
        #
        #       # batch 2
        #       sample_1, ..., class_num_labels,
        #       ...
        #   ]
        output = self._make_semisupervised_batches(
            batch_sizes=batch_sizes,
            num_unlabeled_per_class=num_unlabeled_per_class,
        )

        flow_labels: list[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        offs = 0
        for _ in batch_sizes:
            samples = output[offs : offs + self.num_labels]
            offs += self.num_labels
            labels = output[offs : offs + self.num_labels]
            offs += self.num_labels
            classes = output[offs : offs + self.num_labels]
            offs += self.num_labels

            samples = [torch.from_numpy(s) for s in samples]
            labels = [torch.from_numpy(lbl) for lbl in labels]
            classes = [torch.from_numpy(cla) for cla in classes]
            # Processing and combining in batches
            if config.children:
                samples = [
                    config.process(
                        sample_mat, idx, self.data_config.augment_individually
                    )
                    for idx, sample_mat in enumerate(samples)
                ]
            else:
                samples = [
                    config.process(
                        sample_mat,
                        augment_individually=self.data_config.augment_individually,
                    )
                    for sample_mat in samples
                ]
            flow_labels.append(
                (
                    torch.cat(samples, dim=0),  # (batch_size, H, W)
                    torch.cat(labels, dim=0),  # (batch_size,)
                    torch.cat(classes, dim=0),  # (batch_size,)
                )
            )

        # Shuffling each batch
        output_batches: list[SupervisedSample] = []
        for samples, labels, classes in flow_labels:
            perm = torch.randperm(samples.size(0), device=samples.device)
            samples = samples[perm]
            labels = labels[perm]
            classes = classes[perm]
            output_batches.append((samples, labels, classes))

        return output_batches

    def get_batch(
        self,
        batch_size: int,
        config: AugmentationConfig,
        num_unlabeled_per_class: int = 0,
    ) -> SupervisedSample:
        """Generator producing a single batch of data (meta-train + meta-test)."""
        if num_unlabeled_per_class > 0:
            raise ValueError(
                "Unlabeled samples are currently only supported in balanced inputs."
            )

        samples, labels, classes = self._make_supervised_batch(batch_size=batch_size)
        samples = torch.from_numpy(samples)
        labels = torch.from_numpy(labels)
        classes = torch.from_numpy(classes)
        # Augmentation
        samples = config.process(
            samples, augment_individually=self.data_config.augment_individually
        )

        # NOTE:
        # Here, a full-batch random shuffle is performed, followed by the subsequent steps:
        #
        #   ```python
        #   transformer_samples = samples[:transformer_samples]
        #   cnn_samples = samples[transformer_samples:]
        #   ```
        #
        # When splitting by "location",
        # the transformer might be dominated by just a few classes,
        # while the CNN might be lacking certain classes.
        perm = torch.randperm(samples.size(0), device=samples.device)
        samples = samples[perm]
        labels = labels[perm]
        classes = classes[perm]

        return samples, labels, classes


class HTDataset(Dataset):
    """
    e.g.
       ```python
       assert batch_size % num_labels == 0
       repetitions = batch_size // num_labels

       # (batch_size, channels, flows_shape, flows_shape)
       samples = np.zeros(
           (batch_size, channels, flows_shape, flows_shape),
           dtype=np.float32,
       )
       # [0,1,..,num_labels, ..., 0,1,..,num_labels]
       labels = np.array(list(range(num_labels))*repetitions, dtype=np.int32)
       ds = FakeTorchDataset(samples, labels)
    ```
    """

    def __init__(self, samples: np.ndarray, labels: np.ndarray):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "sample": self.samples[idx],  # (C, H, W)
            "label": self.labels[idx],  # scalar
        }


def make_numpy_data(
    ds: "HTDataset",
    batch_size: int,
    num_labels: int,
    num_samples_per_label: int,
    sample_key: str = "sample",
    label_key: str = "label",
    transpose: bool = True,
    max_batches: Optional[int] = None,
) -> dict[int, np.ndarray]:
    """Makes a label-to-samples dictionary from the PT dataset.

    Arguments:
       ds: PyTorch Dataset. Each item should be a mapping containing sample and label entries.
        {
            "sample": np.ndarray [B, C, H, W],
            "label": np.ndarray [B],
        }
       batch_size: Batch size used by DataLoader.
       num_labels: Total number of labels.
       num_samples_per_label: Maximum samples per label to accumulate; 0 means all.
       sample_key: Key of the sample tensor.
       label_key: Key of the label tensor.
       transpose: If True, the sample is transposed (XY).
       max_batches: If provided, we process no more than this number of batches.

    Returns:
       Dictionary mapping labels to tensors containing all selected samples (N, C, H, W).
    """
    if num_samples_per_label < 0:
        raise ValueError("num_samples_per_label must be nonnegative (0 means all)")

    loader: DataLoader[Mapping[str, Any]] = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
    )
    examples: dict[int, list[np.ndarray]] = {i: [] for i in range(num_labels)}
    batch_index: int = 0

    for batch in loader:
        batch_map: Mapping[str, Any] = batch
        sample = batch_map[sample_key]
        labels = batch_map[label_key]
        # Convert to numpy if needed
        if isinstance(sample, torch.Tensor):
            sample = sample.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        samples_np: np.ndarray = sample
        labels_np: np.ndarray = labels

        # Because the size of a Dataset is generally not an integer multiple of the batch size
        samples: int = labels_np.shape[0]
        for idx in range(samples):
            label: int = int(labels_np[idx])
            if num_samples_per_label == 0 or len(examples[label]) < num_samples_per_label:
                examples[label].append(samples_np[idx])

        # A zero limit means consume the complete dataset, not an empty pool.
        if num_samples_per_label:
            min_examples: int = min(len(v) for v in examples.values())
            if min_examples >= num_samples_per_label:
                break

        batch_index += 1
        if max_batches is not None and batch_index >= max_batches:
            break

    """Stack samples per label

    e.g.
       {label_0: [sample0, sample1, ...],
        label_1: [sample0, sample1, ...],
        ...}
           ↓
       {label_0: np.ndarray [N, C, H, W],
        label_1: np.ndarray [N, C, H, W],
        ...}
    """
    empty = [label for label, rows in examples.items() if not rows]
    if empty:
        raise ValueError(f"No samples found for labels {empty}")

    stacked: dict[int, np.ndarray] = {
        k: np.stack(v, axis=0) for k, v in examples.items()
    }

    # Optional transpose: [N, C, H, W] -> [N, C, W, H]
    if transpose:
        stacked = {k: np.transpose(v, axes=(0, 1, 3, 2)) for k, v in stacked.items()}

    return stacked
