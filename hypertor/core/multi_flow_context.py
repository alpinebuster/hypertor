"""Optional unlabeled auxiliary flow context"""

from __future__ import annotations

import dataclasses
from typing import Optional

from absl import logging
import numpy as np
import torch

from hypertor.core import common_ht, datasets, train_lib


def _validate_enabled(model_config, data_config, count):
    n = model_config.num_labels
    total = model_config.num_transformer_samples
    if n <= 0 or count <= 0:
        raise ValueError(
            "Unlabeled auxiliary-context requires `num_labels > 0` and a positive unlabeled budget"
        )
    support_map = getattr(data_config, "pcap_support_per_class", None)
    query_map = getattr(data_config, "pcap_query_per_class", None)
    classwise_episode = support_map is not None and query_map is not None
    if (support_map is None) != (query_map is None):
        raise ValueError("Adaptive auxiliary-context requires both Support and Query maps")
    if not data_config.balanced_batches and not classwise_episode:
        raise ValueError(
            "Unlabeled auxiliary-context requires balanced batches or an adaptive per-class PCAP episode plan"
        )
    if support_map is not None:
        if not support_map or any(int(value) < 1 for value in support_map.values()):
            raise ValueError("Adaptive Support counts must be positive for every class")
        # The class-keyed map determines the actual labeled Support length for
        # each sampled task. This scalar is only a legacy config hint; the map
        # takes precedence in TaskGenerator.
        labeled = sum(int(value) for value in support_map.values())
    else:
        labeled = total - count
        if labeled < n or labeled % n:
            raise ValueError("Require `samples_transformer = N*K+U`, with `K >= 1`")
    if model_config.generator != "joint":
        raise ValueError(
            "This unlabeled auxiliary-context integration supports only `--layerwise_generator=joint`"
        )
    if model_config.shared_head_weight != 0:
        raise ValueError(
            "Unlabeled auxiliary-context requires `--shared_head_weight=0`"
        )
    return labeled


def load_context(data_config, path, flows_shape, *, label_map=""):
    """Parse/load the same unlabeled PCAPs/cache used by offline preprocessing."""
    from hypertor.core.pcap_cache import load_unlabeled_pcap_dataset

    return load_unlabeled_pcap_dataset(
        data_config, path, flows_shape, label_map=label_map
    )


def append_context(batch, pool, n_way, count, data_config, *, augment_context=True):
    """Append exactly count unlabeled samples to support only; queries unchanged."""
    if count <= 0 or len(pool) < count:
        raise ValueError(f"Need {count} distinct auxiliary rows; available={len(pool)}")
    if batch.transformer_masks is not None:
        raise ValueError("Unexpected pre-existing support attention mask")
    if batch.transformer_real_classes is None:
        raise ValueError("Expected original support global class IDs")
    if not torch.all(
        (batch.transformer_labels >= 0) & (batch.transformer_labels < n_way)
    ):
        raise ValueError("Labeled support contains non-episode labels")
    if not torch.all((batch.cnn_labels >= 0) & (batch.cnn_labels < n_way)):
        raise ValueError("Query labels must be in `0..N-1`")

    indices = np.random.choice(len(pool), size=count, replace=False)
    selected = torch.from_numpy(np.asarray(pool[indices], dtype=np.float32))
    # Only Train context may receive randomized feature augmentation.  The
    # Validation context is drawn from its own Train-only pool but stays clean.
    if augment_context:
        config = datasets.AugmentationConfig(
            random_config=datasets.RandomizedAugmentationConfig(
                smooth_probability=data_config.smooth_probability,
                negate_probability=data_config.negate_probability,
            )
        )
        config.randomize()
        selected = config.process(
            selected, augment_individually=data_config.augment_individually
        )
    selected = selected.to(batch.transformer_samples)
    if selected.shape[1:] != batch.transformer_samples.shape[1:]:
        raise ValueError("Labeled and unlabeled flow feature shapes differ")

    labels = batch.transformer_labels.long()
    real = batch.transformer_real_classes.long()
    unknown = labels.new_full((count,), n_way)
    unknown_real = real.new_full((count,), -1)
    samples = torch.cat((batch.transformer_samples, selected), dim=0)
    labels = torch.cat((labels, unknown), dim=0)
    real = torch.cat((real, unknown_real), dim=0)
    perm = torch.randperm(len(labels), device=labels.device)

    return dataclasses.replace(
        batch,
        transformer_samples=samples[perm],
        transformer_labels=labels[perm],
        transformer_real_classes=real[perm],
        # LayerwiseModel constructs SharedHead based on these bounds, not loss weight.
        real_class_min=None,
        real_class_max=None,
    )


def build_batch_providers(
    numpy_arr,
    model_config,
    dataset_config,
    test_dataset_config,
    *,
    test_numpy_arr=None,
    enabled=False,
    train_path="",
    train_label_map="",
    pretrain_shared_feature=False,
    validation_fraction=0.0,
):
    """Build Train/Validation providers from the Train-only auxiliary pool.

    Auxiliary flows are split into disjoint Train and Validation pools.  The
    returned Test provider is always labeled-only; test-time auxiliary context
    is intentionally not part of this API.
    """
    if test_numpy_arr is None:
        test_numpy_arr = numpy_arr
    if not enabled:
        train_cfg = dataclasses.replace(dataset_config, num_unlabeled_per_class=0, num_unlabeled_per_episode=0)
        test_cfg = dataclasses.replace(test_dataset_config, num_unlabeled_per_class=0, num_unlabeled_per_episode=0)
        return (
            lambda: train_lib.make_dataset(numpy_arr, model_config, train_cfg),
            lambda: train_lib.make_dataset(test_numpy_arr, model_config, test_cfg),
        )

    if dataset_config.dataset_name.lower() not in {"sc", "self-built"}:
        raise ValueError(
            "This unlabeled auxiliary-context integration is configured only for SC now"
        )
    if not train_path or not dataset_config.pcap_path:
        raise ValueError(
            "Unlabeled auxiliary-context requires `--data_pcap_dir` and `--data_unlabeled_pcap_dir`"
        )
    if pretrain_shared_feature:
        raise ValueError(
            "Unlabeled auxiliary-context is for meta-training, not shared-feature pretraining"
        )

    n = model_config.num_labels
    count = dataset_config.auxiliary_count(n)
    labeled_count = _validate_enabled(model_config, dataset_config, count)
    train_cfg = dataclasses.replace(dataset_config, num_unlabeled_per_class=0, num_unlabeled_per_episode=0)
    test_cfg = dataclasses.replace(test_dataset_config, num_unlabeled_per_class=0, num_unlabeled_per_episode=0)
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")

    train_pool = load_context(
        train_cfg, train_path, model_config.flows_shape, label_map=train_label_map
    )
    validation_pool: Optional[np.ndarray] = None
    if validation_fraction:
        classwise_episode = (
            test_cfg.pcap_support_per_class is not None
            and test_cfg.pcap_query_per_class is not None
        )
        if not test_cfg.balanced_batches and not classwise_episode:
            raise ValueError(
                "Unlabeled auxiliary-context Validation requires balanced batches or an adaptive per-class PCAP episode plan"
            )
        if len(train_pool) < 2 * count:
            raise ValueError(
                f"Need at least {2 * count} independent Train auxiliary rows for Fit/Validation"
            )
        rng = np.random.default_rng(
            np.random.SeedSequence([dataset_config.pcap_split_seed, 991])
        )
        order = rng.permutation(len(train_pool))
        nv = min(
            len(train_pool) - count,
            max(count, round(len(train_pool) * validation_fraction)),
        )
        validation_pool, train_pool = train_pool[order[:nv]], train_pool[order[nv:]]

    for name, pool in (("train", train_pool), ("validation", validation_pool)):
        if pool is not None and len(pool) < count:
            raise ValueError(
                f"{name} context requires {count} rows; available={len(pool)}"
            )
    logging.info(
        "[UNLABELED] N=%d labeled=%d train_context=%d validation_context=%d test_context=0",
        n,
        labeled_count,
        count,
        count if validation_pool is not None else 0,
    )

    def provider(arr, cfg, pool, *, augment_context):
        # Copy only the episode-size config; keep all live model/prototype settings intact
        labeled_model_cfg = dataclasses.replace(
            model_config, num_transformer_samples=labeled_count
        )
        batch = train_lib.make_dataset(arr, labeled_model_cfg, cfg)
        if pool is None:
            return dataclasses.replace(batch, real_class_min=None, real_class_max=None)

        return append_context(
            batch, pool, n, count, cfg, augment_context=augment_context
        )

    return (
        lambda: provider(
            numpy_arr, train_cfg, train_pool, augment_context=True
        ),
        lambda: provider(
            test_numpy_arr, test_cfg, validation_pool, augment_context=False
        ),
    )


def evaluation_provider(
    arr, model_config, cfg, path, label_map="", *, context_seed=2027
):
    """Create a labeled-only Test provider.

    ``path`` and ``label_map`` remain for CLI compatibility, but non-empty
    values are rejected: auxiliary flows are a Train/Validation resource and
    must never enter Test episodes.
    """
    if path or label_map:
        raise ValueError(
            "Test-time unlabeled auxiliary flows are disabled; clear "
            "test_unlabeled_pcap_dir and test_unlabeled_pcap_label_map."
        )
    u = cfg.auxiliary_count(model_config.num_labels)
    labeled = _validate_enabled(model_config, cfg, u)
    cfg = dataclasses.replace(cfg, num_unlabeled_per_class=0, num_unlabeled_per_episode=0)
    labeled_cfg = dataclasses.replace(model_config, num_transformer_samples=labeled)

    def provider():
        batch = train_lib.make_dataset(arr, labeled_cfg, cfg)
        return dataclasses.replace(batch, real_class_min=None, real_class_max=None)

    return provider
