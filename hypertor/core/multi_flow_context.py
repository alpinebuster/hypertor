"""Optional unlabeled auxiliary flow context"""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path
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
            "Unlabeled auxiliary-context requires `num_labels > 0` and `unlabeled_samples_per_class > 0`"
        )
    if not data_config.balanced_batches:
        raise ValueError(
            "Unlabeled auxiliary-context requires `--balanced_batches=True`"
        )
    support_map = getattr(data_config, "pcap_support_per_class", None)
    if support_map is not None:
        if not support_map or any(int(value) < 1 for value in support_map.values()):
            raise ValueError("Adaptive Support counts must be positive for every class")
        # The class-keyed map determines the actual labeled Support length for
        # each sampled task. This scalar is only a legacy config hint; the map
        # takes precedence in TaskGenerator.
        labeled = sum(int(value) for value in support_map.values())
    else:
        labeled = total - n * count
        if labeled < n or labeled % n:
            raise ValueError("Require `samples_transformer = N*(K+U)`, with `K >= 1`")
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


def append_context(batch, pool, n_way, count, data_config):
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
    # The auxiliary pool is one unknown group; no class-conditioned augmentation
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
    test_path="",
    train_label_map="",
    test_label_map="",
    pretrain_shared_feature=False,
    validation_fraction=0.0,
):
    """Construct providers once; the disabled branch performs no auxiliary I/O."""
    if test_numpy_arr is None:
        test_numpy_arr = numpy_arr
    if not enabled:
        train_cfg = dataclasses.replace(dataset_config, num_unlabeled_per_class=0)
        test_cfg = dataclasses.replace(test_dataset_config, num_unlabeled_per_class=0)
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

    u_per_class = dataset_config.num_unlabeled_per_class
    labeled_count = _validate_enabled(model_config, dataset_config, u_per_class)
    n = model_config.num_labels
    count = n * u_per_class
    train_cfg = dataclasses.replace(dataset_config, num_unlabeled_per_class=0)
    test_cfg = dataclasses.replace(test_dataset_config, num_unlabeled_per_class=0)
    if test_path and not test_cfg.balanced_batches:
        raise ValueError(
            "Unlabeled auxiliary-context test requires `balanced_batches=True`"
        )

    train_pool = load_context(
        train_cfg, train_path, model_config.flows_shape, label_map=train_label_map
    )
    test_pool: Optional[np.ndarray] = None
    if test_path and validation_fraction:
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
        test_pool, train_pool = train_pool[order[:nv]], train_pool[order[nv:]]
    elif test_path:
        if (
            Path(test_path).expanduser().resolve()
            == Path(train_path).expanduser().resolve()
        ):
            if not train_cfg.pcap_train_fraction:
                logging.warning(
                    "[UNLABELED] Train/test context directory is identical; verify the split before reporting results"
                )
        test_pool = load_context(
            test_cfg, test_path, model_config.flows_shape, label_map=test_label_map
        )

    for name, pool in (("train", train_pool), ("test", test_pool)):
        if pool is not None and len(pool) < count:
            raise ValueError(
                f"{name} context requires {count} rows; available={len(pool)}"
            )
    logging.info(
        "[UNLABELED] N=%d labeled=%d train_context=%d test_context=%d",
        n,
        labeled_count,
        count,
        count if test_pool is not None else 0,
    )

    def provider(arr, cfg, pool):
        # Copy only the episode-size config; keep all live model/prototype settings intact
        labeled_model_cfg = dataclasses.replace(
            model_config, num_transformer_samples=labeled_count
        )
        batch = train_lib.make_dataset(arr, labeled_model_cfg, cfg)
        if pool is None:
            return dataclasses.replace(batch, real_class_min=None, real_class_max=None)

        return append_context(batch, pool, n, count, cfg)

    return lambda: provider(numpy_arr, train_cfg, train_pool), lambda: provider(
        test_numpy_arr, test_cfg, test_pool
    )


def evaluation_provider(
    arr, model_config, cfg, path, label_map="", *, context_seed=2027
):
    """Use real auxiliary flows in evaluation, never masked labeled examples."""
    u = cfg.num_unlabeled_per_class
    labeled = _validate_enabled(model_config, cfg, u)
    cfg = dataclasses.replace(cfg, num_unlabeled_per_class=0)
    labeled_cfg = dataclasses.replace(model_config, num_transformer_samples=labeled)
    count = model_config.num_labels * u
    pool = (
        load_context(cfg, path, model_config.flows_shape, label_map=label_map)
        if path
        else None
    )
    if pool is not None and len(pool) < count:
        raise ValueError(
            f"Evaluation needs {count} auxiliary rows; available={len(pool)}"
        )

    # Context sampling must not advance the labeled episode RNGs.
    context_rng = np.random.default_rng(context_seed)

    def provider():
        batch = train_lib.make_dataset(arr, labeled_cfg, cfg)
        if pool is None:
            return dataclasses.replace(batch, real_class_min=None, real_class_max=None)
        py_state, np_state = random.getstate(), np.random.get_state()
        torch_state = torch.get_rng_state()
        seed = int(context_rng.integers(0, 2**32 - 1))

        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            return append_context(batch, pool, model_config.num_labels, count, cfg)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)

    return provider
