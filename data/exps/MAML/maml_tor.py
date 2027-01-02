"""MAML on HyperTor raw-flow cache with deterministic flow-level train/test split."""

import argparse
import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import statistics
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call, grad

from hypertor.core import baseline_validation as validation
from hypertor.core.run_directories import resolve_output_dir
from hypertor.core.experiment_artifacts import (
    finish_experiment,
    start_experiment,
    update_experiment_data,
)
from hypertor.core.episode_capacity import (
    apply_adaptive_query,
    query_metadata,
    rebalance_split_counts,
    count_for_class,
    required_test_flows,
)
from hypertor.core.baseline_validation import add_validation_flags
from hypertor.core.flow_episodes import sample_disjoint_flow_episode
from hypertor.aug.tcp import tor
from hypertor.aug.tcp.tor import TCPSequenceSimulator, TCPAugmentationConfig
from hypertor.core import pcap_cache as pc
from hypertor.core.metrics import class_balanced_accuracy
from hypertor.core.common_ht import DatasetConfig
from hypertor.core.normalization import HyperTransformerBatchNorm2d


MAML_INPUT_FEATURE_NAMES = pc.HYPERTOR_FEATURE_NAMES


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(n_way, channels=64, norm="batch"):
    if norm not in {"batch", "group", "running-batch"}:
        raise ValueError(f"Unsupported normalization: {norm}")
    layers = []
    for i in range(3):
        if norm == "group":
            normalization = nn.GroupNorm(1, channels)
        else:
            normalization = HyperTransformerBatchNorm2d(
                channels,
                affine=True,
                use_running_stats_in_eval=(norm == "running-batch"),
            )
        layers += [
            nn.Conv2d(1 if i == 0 else channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((1, 2), ceil_mode=True),
            normalization,
        ]

    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, n_way)
    )


def support_loss(net, params, buffers, x, y):
    """Original MAML support objective: sample-mean cross entropy."""
    logits = functional_call(net, (params, buffers), (x,))
    return F.cross_entropy(logits, y)


def task_loss(net, params, buffers, xs, ys, xq, yq, steps, lr):
    # `torch.func.grad` is differentiable but rejects in-place BatchNorm buffer
    # updates. Use current-batch moments in the gradient transform, then mirror
    # each reference BN update in a no-grad forward outside that transform.
    reference_bn = [
        module
        for module in net.modules()
        if isinstance(module, HyperTransformerBatchNorm2d)
    ]
    for module in reference_bn:
        module._functional_no_running_update = True
    try:
        gradient = grad(lambda p: support_loss(net, p, buffers, xs, ys))
        for _ in range(steps):
            g = gradient(params)
            if reference_bn and net.training:
                for module in reference_bn:
                    module._functional_no_running_update = False
                try:
                    with torch.no_grad():
                        functional_call(net, (params, buffers), (xs,))
                finally:
                    for module in reference_bn:
                        module._functional_no_running_update = True
            params = {k: p - lr * g[k] for k, p in params.items()}

        logits = functional_call(net, (params, buffers), (xq,))
    finally:
        for module in reference_bn:
            module._functional_no_running_update = False

    if reference_bn and net.training:
        with torch.no_grad():
            functional_call(net, (params, buffers), (xq,))

    # The PyTorch reference uses ordinary mean CE over all Query examples.
    # Class-balanced accuracy is retained as a secondary diagnostic only.
    return F.cross_entropy(logits, yq), (logits.argmax(dim=1) == yq).float().mean()


def adapt_eval(net, xs, ys, steps, lr):
    # Each episode starts from theta; no optimizer state or persistent mutations
    params = {
        k: p.detach().clone().requires_grad_(True) for k, p in net.named_parameters()
    }
    buffers = dict(net.named_buffers())
    with torch.enable_grad():
        for _ in range(steps):
            loss = support_loss(net, params, buffers, xs, ys)
            gs = torch.autograd.grad(loss, tuple(params.values()))
            params = {
                k: (p - lr * g).detach().requires_grad_(True)
                for (k, p), g in zip(params.items(), gs)
            }
    return {k: p.detach() for k, p in params.items()}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak(device):
    return (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    )


def reset_peak(device):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def to_device(episode, device):
    return tuple(x.to(device) for x in episode)


def parse_labels(text):
    if text is None:
        return None

    result = []
    for part in text.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            result.extend(range(a, b + 1))
        else:
            result.append(int(part))
    if (
        not result
        or len(set(result)) != len(result)
        or not set(result) <= set(range(8))
    ):
        raise ValueError(f"Invalid class IDs: {result}")

    return result


def build_tcp_augmentation(args, enabled):
    """Build HyperTor's TCP simulator config for one already-split flow pool."""
    opts = dict(
        simulate_nagle=enabled and args.nagle,
        simulate_packet_shift=enabled and args.shift,
        simulate_packet_loss=enabled and args.loss,
        simulate_packet_duplication=enabled and args.duplication,
        target_seq_len=args.seq_len,
        drop_seq_len=args.drop_seq_len,
        num_newold_flows=1,
        simulation_seeds=tuple(args.simulation_seeds),
        simulation_samples_perclass=args.simulation_samples_perclass,
    )
    if args.tcp_config_json:
        extra = json.loads(Path(args.tcp_config_json).expanduser().read_text())
        if not isinstance(extra, dict):
            raise ValueError("--tcp-config-json must contain a JSON object")
        forbidden = set(opts) & set(extra)
        if forbidden:
            raise ValueError(f"Use CLI flags for {sorted(forbidden)}")
        opts.update(extra)

    return TCPAugmentationConfig(**opts)


def split_flow_references(selected, train_fraction, split_seed, min_test_flows=0):
    """Deterministically split per class, moving only a Test-capacity shortfall."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1")

    train_refs, test_refs, stats = {}, {}, {}
    for label, refs in sorted(selected.items()):
        if len(refs) < 2:
            raise ValueError(
                f"class {label} has only {len(refs)} eligible flows; "
                "at least two are required for a train/test split"
            )

        n_train, n_test, moved = rebalance_split_counts(
            len(refs), train_fraction, min_test_flows, label=label
        )
        rng = np.random.default_rng(
            np.random.SeedSequence([int(split_seed), int(label)])
        )
        order = rng.permutation(len(refs))
        train_idx = np.sort(order[:n_train])
        test_idx = np.sort(order[n_train : n_train + n_test])

        train_part = [refs[int(i)] for i in train_idx]
        test_part = [refs[int(i)] for i in test_idx]
        train_ids = {(str(db), int(identity)) for db, identity, _ in train_part}
        test_ids = {(str(db), int(identity)) for db, identity, _ in test_part}
        if train_ids & test_ids:
            raise RuntimeError(f"class {label}: train/test flow overlap")

        train_refs[label] = train_part
        test_refs[label] = test_part
        requested_train = min(max(int(len(refs) * train_fraction), 1), len(refs) - 1)
        requested_test = len(refs) - requested_train
        stats[str(label)] = {
            "total_flows": int(len(refs)),
            "requested_train_flows": int(requested_train),
            "requested_test_flows": int(requested_test),
            "train_flows": int(len(train_part)),
            "test_flows": int(len(test_part)),
            "moved_train_to_test": int(moved),
            "minimum_test_flows": int(min_test_flows),
        }

    return train_refs, test_refs, stats


def _read_maml_split_cache(path, cache_key, height, seq_len):
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata.get("cache_key") != cache_key:
                raise ValueError("MAML split cache key mismatch")
            labels = [int(x) for x in metadata["labels"]]
            train = {label: stored[f"train_class_{label}"].copy() for label in labels}
            test = {label: stored[f"test_class_{label}"].copy() for label in labels}
            train_groups = {
                label: stored[f"train_groups_{label}"].astype(str, copy=True)
                for label in labels
            }
            test_groups = {
                label: stored[f"test_groups_{label}"].astype(str, copy=True)
                for label in labels
            }

        expected = (1, height, seq_len)
        for split_name, data in (("train", train), ("test", test)):
            for label, array in data.items():
                if (
                    array.ndim != 4
                    or array.shape[1:] != expected
                    or array.dtype != np.float32
                    or len(array) == 0
                    or not np.isfinite(array).all()
                ):
                    raise ValueError(
                        f"Invalid {split_name} cache array for class {label}: "
                        f"shape={array.shape}, dtype={array.dtype}"
                    )
                groups = (
                    train_groups[label] if split_name == "train" else test_groups[label]
                )
                if (
                    groups.ndim != 1
                    or len(groups) != len(array)
                    or np.any(groups == "")
                ):
                    raise ValueError(
                        f"Invalid {split_name} source Flow IDs for class {label}"
                    )

        for label in labels:
            if np.intersect1d(train_groups[label], test_groups[label]).size:
                raise ValueError(f"class {label}: Train/Test source Flow overlap")
            if len(np.unique(test_groups[label])) != len(test_groups[label]):
                raise ValueError(f"class {label}: duplicate Test source Flow IDs")
        return train, test, train_groups, test_groups, metadata
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        logging.warning("[MAML SPLIT CACHE INVALID] %s: %s; rebuilding", path, exc)
        return None


def _save_maml_split_cache(
    path, cache_key, train, test, train_groups, test_groups, metadata
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": np.asarray(
            json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False)
        )
    }
    for label, array in train.items():
        payload[f"train_class_{label}"] = array
    for label, array in test.items():
        payload[f"test_class_{label}"] = array
    for label, groups in train_groups.items():
        payload[f"train_groups_{label}"] = np.asarray(groups, dtype=str)
    for label, groups in test_groups.items():
        payload[f"test_groups_{label}"] = np.asarray(groups, dtype=str)

    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _shuffle_class_ids(train, test, split_stats, seed, train_groups, test_groups):
    """Match HyperTor pcap_cache's optional post-extraction label permutation."""
    if seed <= 0:
        return train, test, split_stats, train_groups, test_groups

    keys = sorted(train)
    if sorted(test) != keys:
        raise ValueError("Train/test split has different class IDs")

    order = keys.copy()
    random.Random(seed).shuffle(order)
    train = {new: train[original] for new, original in zip(keys, order)}
    test = {new: test[original] for new, original in zip(keys, order)}
    train_groups = {new: train_groups[original] for new, original in zip(keys, order)}
    test_groups = {new: test_groups[original] for new, original in zip(keys, order)}
    remapped_stats = {}
    for new, original in zip(keys, order):
        row = dict(split_stats[str(original)])
        row["original_class_id"] = int(original)
        remapped_stats[str(new)] = row

    return train, test, remapped_stats, train_groups, test_groups


def load_split_data(args):
    """Extract one PCAP pool through HyperTor raw cache, then split by flow ID.

    Raw SQLite flow caches are shared with HyperTor/LEXNet. The split-specific
    NumPy cache is created only after original flows have been partitioned, so
    TCP augmentation views cannot cross the train/test boundary.
    """
    root = Path(args.data_pcap_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"PCAP directory does not exist: {root}")

    options = pc.PcapOptions(
        recursive=args.recursive,
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        active_timeout=getattr(args, "active_timeout", 120),
        label_map=args.label_map,
        strict_labels=not args.skip_unknown_labels,
        deduplicate=args.deduplicate,
        fingerprint=args.fingerprint,
        sampling_seed=args.pcap_sampling_seed,
        include_udp=args.include_udp,
        parser_backend=args.pcap_backend,
    )
    raw_cache = Path(args.cache_dir).expanduser().resolve() / "pcap" / args.dataset
    records = pc._inventory(root, options)
    raw_cache_version = pc.RAW_CACHE_VERSION
    view_cache_version = pc.VIEW_CACHE_VERSION

    # This is the same raw-cache namespace and lock used by HyperTor and LEXNet
    with pc._build_lock(raw_cache / ".build.lock"):
        unique, duplicates = pc._deduplicate(
            root, records, raw_cache, options.deduplicate
        )
        raw_sources, skipped_pcaps = pc._collect_raw_sources(
            root, unique, raw_cache, options
        )
        pc._log_raw_flow_inventory(raw_sources, options)
        selected, candidate_counts = pc._select_flows(
            raw_sources,
            args.samples_per_label,
            args.drop_seq_len,
            options.sampling_seed,
        )

    if not selected:
        raise ValueError(f"No eligible labeled flows in {root}")
    if pc._inventory(root, options) != records:
        raise RuntimeError("PCAP inventory changed during raw-cache extraction")

    min_test_flows = required_test_flows(
        args.k_shot,
        args.q_query,
        adaptive_k=getattr(args, "adaptive_query", False),
    )
    train_selected, test_selected, split_stats = split_flow_references(
        selected, args.train_fraction, args.split_seed, min_test_flows
    )
    train_aug = build_tcp_augmentation(args, args.tcp_aug)
    # Strict protocol: Test Support and Query are always original, unaugmented flows.
    test_aug_enabled = False
    test_aug = build_tcp_augmentation(args, test_aug_enabled)

    try:
        simulator_hash = pc._file_sha256(Path(tor.__file__))
    except OSError:
        simulator_hash = "unavailable"

    signature = {
        "baseline_validation_sha256": pc._file_sha256(Path(validation.__file__)),
        "schema": "maml-flow-group-disjoint-episodes-paired-train-views-clean-test-v6",
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "skipped_pcaps": skipped_pcaps,
        "raw_cache_version": raw_cache_version,
        "view_cache_version": view_cache_version,
        "normalization": dict(pc.NORMALIZATION),
        "simulator_sha256": simulator_hash,
        "maml_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pcap_options": dataclasses.asdict(options),
        "selection": {
            "samples_per_label": args.samples_per_label,
            "minimum_packets": args.drop_seq_len,
            "sampling_seed": options.sampling_seed,
        },
        "split": {
            "train_fraction": args.train_fraction,
            "split_seed": args.split_seed,
            "minimum_test_flows": min_test_flows,
        },
        "simulation_views_per_flow": int(args.simulation_views_per_flow),
        "train_augmentation": dataclasses.asdict(train_aug),
        "test_augmentation": dataclasses.asdict(test_aug),
        "shape": [args.height, args.seq_len],
        "input_features": list(MAML_INPUT_FEATURE_NAMES),
        "numpy_version": np.__version__,
    }
    cache_key = pc._digest(signature)
    split_cache = (
        Path(args.cache_dir).expanduser().resolve()
        / "maml"
        / args.dataset
        / f"{cache_key}.npz"
    )
    pc.log_pcap_view_hash(cache_key, args.dataset, "maml/train-test", split_cache)

    cached = _read_maml_split_cache(split_cache, cache_key, args.height, args.seq_len)
    if cached is None:
        with pc._build_lock(split_cache.with_suffix(".lock")):
            cached = _read_maml_split_cache(
                split_cache, cache_key, args.height, args.seq_len
            )
            if cached is None:
                logging.info("[MAML SPLIT CACHE MISS] %s", split_cache)
                train_arrays, train_provenance, train_aug_counts = (
                    validation.build_training_views(
                        pc,
                        train_selected,
                        train_aug,
                        test_aug,
                        TCPSequenceSimulator,
                        views_per_flow=args.simulation_views_per_flow,
                    )
                )
                test_arrays, test_provenance, test_aug_counts = pc._build_arrays(
                    test_selected, test_aug, TCPSequenceSimulator
                )
                if set(train_arrays) != set(test_arrays):
                    raise ValueError("Train/test extraction produced different classes")
                if any(
                    int(count.get("augmented", 0)) != 0
                    for count in test_aug_counts.values()
                ):
                    raise RuntimeError(
                        "Clean Test invariant violated: HyperTor generated augmented Test samples"
                    )
                train_data = {
                    int(label): np.asarray(
                        pc.select_hypertor_feature_axis(array, axis=2),
                        dtype=np.float32,
                    )
                    for label, array in train_arrays.items()
                }
                test_data = {
                    int(label): np.asarray(
                        pc.select_hypertor_feature_axis(array, axis=2),
                        dtype=np.float32,
                    )
                    for label, array in test_arrays.items()
                }
                train_groups = {
                    int(label): np.asarray(
                        train_provenance[f"base_id_{label}"], dtype=str
                    )
                    for label in train_arrays
                }
                test_groups = {
                    int(label): np.asarray(
                        test_provenance[f"base_id_{label}"], dtype=str
                    )
                    for label in test_arrays
                }
                if pc._inventory(root, options) != records:
                    raise RuntimeError(
                        "PCAP inventory changed during split-cache construction"
                    )

                for label in sorted(train_data):
                    if len(train_data[label]) == 0 or len(test_data[label]) == 0:
                        raise ValueError(f"class {label} has an empty train/test split")
                    row = split_stats[str(label)]
                    row["train_array_samples"] = int(len(train_data[label]))
                    row["test_array_samples"] = int(len(test_data[label]))
                    row["train_augmented_samples"] = int(
                        train_aug_counts[str(label)]["augmented"]
                    )
                    row["train_augmented_views"] = int(
                        train_aug_counts[str(label)].get("augmented_views", 0)
                    )
                    row["train_unique_augmented_sources"] = int(
                        train_aug_counts[str(label)].get("unique_augmented_sources", 0)
                    )
                    row["test_augmented_samples"] = int(
                        test_aug_counts[str(label)]["augmented"]
                    )
                    row["eligible_flows_before_sampling"] = int(
                        candidate_counts.get(label, 0)
                    )
                    row["train_unique_source_flows"] = int(
                        len(np.unique(train_groups[label]))
                    )
                    row["test_unique_source_flows"] = int(
                        len(np.unique(test_groups[label]))
                    )

                metadata = {
                    "cache_key": cache_key,
                    "signature": signature,
                    "labels": sorted(train_data),
                    "split_stats": split_stats,
                    "duplicates": duplicates,
                }
                _save_maml_split_cache(
                    split_cache,
                    cache_key,
                    train_data,
                    test_data,
                    train_groups,
                    test_groups,
                    metadata,
                )
                cached = (train_data, test_data, train_groups, test_groups, metadata)
                logging.info("[MAML SPLIT CACHE SAVE] %s", split_cache)

    train_data, test_data, train_groups, test_groups, metadata = cached
    split_stats = metadata["split_stats"]
    train_data, test_data, split_stats, train_groups, test_groups = _shuffle_class_ids(
        train_data,
        test_data,
        split_stats,
        args.shuffle_labels_seed,
        train_groups,
        test_groups,
    )
    for label, array in test_data.items():
        row = split_stats[str(label)]
        if int(row.get("test_augmented_samples", -1)) != 0:
            raise RuntimeError(
                f"Clean Test invariant violated for class {label}: augmented samples in cache"
            )
        if len(array) != int(row["test_flows"]):
            raise RuntimeError(
                f"Clean Test invariant violated for class {label}: array rows do not equal original Test flows"
            )

    def make_episode_config(augmentation):
        return DatasetConfig(
            dataset_name=args.dataset,
            pcap_path=str(root),
            cache_path=str(Path(args.cache_dir).expanduser().resolve()),
            tcp_aug_config=augmentation,
            balanced_batches=True,
            num_unlabeled_per_class=0,
            shuffle_labels_seed=args.shuffle_labels_seed,
            num_samples_per_label=args.samples_per_label,
            smooth_probability=0.0,
            negate_probability=0.0,
            pcap_options=dataclasses.asdict(options),
        )

    return (
        make_episode_config(train_aug),
        train_data,
        train_groups,
        make_episode_config(test_aug),
        test_data,
        test_groups,
        split_stats,
        cache_key,
        str(split_cache),
        test_aug_enabled,
    )


class Episodes:
    def __init__(self, cfg, data, labels, n_way, k, q, shape, groups=None):
        self.n_way, self.k, self.q = n_way, k, q
        labels = sorted(data) if labels is None else labels
        if not 2 <= n_way <= len(labels) <= 8:
            raise ValueError(f"n_way={n_way}, selected classes={labels}")
        for c in labels:
            if c not in data:
                raise ValueError(f"Missing class {c}; available={sorted(data)}")
            if data[c].shape[1:] != (1, *shape):
                raise ValueError(f"Invalid class {c} shape: {data[c].shape}")
            group_count = (
                len(np.unique(groups[c]))
                if groups is not None and c in groups
                else len(data[c])
            )
            k_class = count_for_class(k, c)
            q_class = count_for_class(q, c)
            if group_count < k_class + q_class:
                raise ValueError(
                    f"Class {c}: only {group_count} independent source Flows; "
                    f"disjoint {k_class}-shot/{q_class}-query episodes require "
                    f"{k_class + q_class}. Increase --samples-per-label or lower "
                    "--train-fraction."
                )

        self.data = data
        self.groups = groups
        self.sample_episode = sample_disjoint_flow_episode
        self.n_way, self.k, self.q = n_way, k, q
        self.labels = labels

    def __call__(self):
        xs, ys, xq, yq = self.sample_episode(
            self.data,
            self.labels,
            self.n_way,
            self.k,
            self.q,
            self.groups,
        )
        return xs, ys, xq, yq


def meta_step(net, optimizer, batch, steps, lr):
    params, buffers = dict(net.named_parameters()), dict(net.named_buffers())
    optimizer.zero_grad(set_to_none=True)
    # Accept the historical stacked 4-tensor batch used by smoke/reference
    # tests, as well as a list of variable-length per-task tuples.
    if len(batch) == 4 and all(torch.is_tensor(item) for item in batch):
        tasks = list(zip(*batch))
    else:
        tasks = batch
        
    # Full second-order MAML. The reference calls backward once per task and
    # therefore SUMS task gradients before the outer Adam update. Keep the
    # reported loss/accuracy averaged for readable logs.
    loss, acc = 0.0, 0.0
    for task in tasks:
        l, a = task_loss(net, params, buffers, *task, steps, lr)
        l.backward()
        loss = loss + l.detach() / len(tasks)
        acc = acc + a.detach() / len(tasks)

    optimizer.step()
    return loss, acc


def build_meta_optimizer(net, args):
    """Build the outer optimizer used by the official PyTorch MAML example."""
    return torch.optim.Adam(
        net.parameters(), lr=args.meta_lr, weight_decay=args.weight_decay
    )


def meta_training_config(args):
    return {
        "optimizer": "Adam",
        "meta_lr": float(args.meta_lr),
        "weight_decay": float(args.weight_decay),
        "task_num": int(args.task_num),
        "inner_steps": int(args.inner_steps),
        "inner_lr": float(args.inner_lr),
        "train_steps": int(args.train_steps),
        "gradient_order": "second_order",
        "task_gradient_reduction": "sum_like_pytorch_reference",
    }


def train(net, episodes, args, device, selector=None):
    net.train()
    opt = build_meta_optimizer(net, args)
    reset_peak(device)
    t0 = time.perf_counter()
    for step in range(1, args.train_steps + 1):
        # Per-class K/Q can make episode tensor lengths differ when N-way is
        # smaller than the available class pool; process each task independently.
        batch = [to_device(episodes(), device) for _ in range(args.task_num)]
        loss, acc = meta_step(net, opt, batch, args.inner_steps, args.inner_lr)
        if step == 1 or step % args.log_every == 0 or step == args.train_steps:
            print(
                f"step={step} loss={loss.item():.5f} acc={acc.item() * 100:.2f}%",
                flush=True,
            )
        del batch, loss, acc
        if selector is not None and selector.check(net, step):
            break

    if selector is not None:
        selector.restore(net)
    sync(device)
    seconds = time.perf_counter() - t0
    mem = peak(device)
    if selector is not None and mem is not None:
        mem = max(mem, selector.peak)
    opt.zero_grad(set_to_none=True)

    return seconds, mem


def evaluate(net, episodes, args, device):
    # Reference BatchNorm uses current-batch moments during both train and eval;
    # `--norm group` is an explicit distribution-robustness ablation.
    net.eval()
    buffers = dict(net.named_buffers())
    sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    adapt_times, query_times, accs, class_balanced_accs = [], [], [], []
    correct_counts, query_counts = [], []

    def one(measured):
        xs, ys, xq, yq = to_device(episodes(), device)
        sync(device)
        start = time.perf_counter()
        params = adapt_eval(net, xs, ys, args.test_inner_steps, args.inner_lr)
        sync(device)
        middle = time.perf_counter()
        with torch.no_grad():
            logits = functional_call(net, (params, buffers), (xq,))

        sync(device)
        end = time.perf_counter()
        if measured:
            adapt_times.append((middle - start) * 1000.0)
            query_times.append((end - middle) * 1000.0)
            predictions = logits.argmax(dim=1)
            correct_counts.append(int((predictions == yq).sum().item()))
            query_counts.append(int(yq.numel()))
            accs.append((predictions == yq).float().mean().item() * 100.0)
            class_balanced_accs.append(
                class_balanced_accuracy(logits, yq).item() * 100.0
            )

    for _ in range(args.warmup):
        one(False)

    seed_all(args.eval_seed)
    reset_peak(device)
    for _ in range(args.eval_episodes):
        one(True)

    sync(device)
    mem = peak(device)
    # Match the reference test loop: concatenate Query predictions and compute
    # one sample-weighted accuracy. Keep episode/class-balanced summaries too.
    avg = 100.0 * sum(correct_counts) / sum(query_counts)
    std = statistics.stdev(class_balanced_accs) if len(class_balanced_accs) > 1 else 0.0

    return dict(
        accuracy_pct=statistics.mean(class_balanced_accs),
        micro_accuracy_pct=avg,
        episode_accuracy_mean_pct=statistics.mean(accs),
        class_balanced_accuracy_pct=statistics.mean(class_balanced_accs),
        episode_accuracy_std_pct=std,
        episode_accuracy_ci95_approx_pct=1.96 * std / math.sqrt(len(accs)),
        adaptation_ms=statistics.mean(adapt_times),
        query_ms_per_episode=statistics.mean(query_times),
        adaptation_p50_ms=statistics.median(adapt_times),
        query_p50_ms=statistics.median(query_times),
        adaptation_p95_ms=float(np.percentile(adapt_times, 95)),
        query_p95_ms=float(np.percentile(query_times, 95)),
        eval_peak_memory_gb=mem,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pcap-backend", choices=("darkflow",), default="darkflow")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument(
        "--dataset", choices=["cicdarknet", "tcub", "safesurf2025", "sc"], default="sc"
    )
    p.add_argument("--data-pcap-dir", default="")
    p.add_argument("--train-labels")
    p.add_argument("--test-labels")
    p.add_argument("--label-map", default="")
    p.add_argument("--cache-dir", default="./cache")
    p.add_argument("--output-dir", default="./maml_results")
    p.add_argument("--output-dir-exact", action="store_true", help="Use a fresh exact run directory (launcher use)")
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-unknown-labels", action="store_true")
    p.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fingerprint", choices=["stat", "sha256"], default="stat")
    p.add_argument("--packet-limit", type=int, default=None)
    p.add_argument("--idle-timeout", type=float, default=30.0)
    p.add_argument("--active-timeout", type=int, default=120)
    p.add_argument("--pcap-sampling-seed", type=int, default=2026)
    p.add_argument(
        "--include-udp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to UDP and ICMPv4/v6 flows; default is TCP-only",
    )
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--shuffle-labels-seed", type=int, default=0)
    p.add_argument("--height", type=int, default=3)
    p.add_argument("--seq-len", "--seqlen", dest="seq_len", type=int, default=32)
    p.add_argument("--drop-seq-len", type=int, default=5)
    p.add_argument("--samples-per-label", type=int, default=0)
    p.add_argument("--tcp-aug", action="store_true")
    p.add_argument("--clean-test", action="store_true")
    for flag, default in [
        ("nagle", True),
        ("shift", False),
        ("loss", False),
        ("duplication", False),
    ]:
        p.add_argument(
            "--" + flag, action=argparse.BooleanOptionalAction, default=default
        )
    p.add_argument(
        "--simulation-seeds",
        type=int,
        nargs=2,
        default=[2026, 2026],
        help="Inclusive TCP augmentation seed range; default creates one view per selected TCP Flow.",
    )
    p.add_argument("--simulation-samples-perclass", type=int, default=0, help="0 augments every eligible training TCP Flow")
    p.add_argument(
        "--simulation-views-per-flow",
        type=int,
        choices=range(1, 5),
        default=2,
        help="Number of deterministic augmented views per selected TCP Flow (1..4).",
    )
    p.add_argument("--tcp-config-json")
    p.add_argument("--n-way", type=int, default=None)
    p.add_argument("--k-shot", type=int, choices=[5, 10, 20], default=10)
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument(
        "--norm",
        choices=["batch", "group", "running-batch"],
        default="batch",
        help=(
            "Default HyperTransformer BatchNorm uses current-batch moments in "
            "train and eval; GroupNorm and running-stat eval are ablations."
        ),
    )
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--test-inner-steps", type=int, default=None)
    p.add_argument("--inner-lr", type=float, default=0.1)
    p.add_argument("--meta-lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--task-num", type=int, default=32)
    p.add_argument("--train-steps", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-only-checkpoint")

    add_validation_flags(p)

    return p


def smoke_test():
    torch.set_num_threads(1)
    seed_all(1)
    net = build_model(3, 8)
    xs = torch.randn(2, 6, 1, 3, 32)
    ys = torch.arange(3).repeat(2).repeat(2, 1)
    xq = torch.randn(2, 9, 1, 3, 32)
    yq = torch.arange(3).repeat(3).repeat(2, 1)
    batch = (xs, ys, xq, yq)
    net2 = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    opt2 = torch.optim.Adam(net2.parameters(), lr=0.001)
    before = {k: p.detach().clone() for k, p in net.named_parameters()}
    l1, a1 = meta_step(net, opt, batch, 2, 0.1)
    # Independent reference: explicitly retain the inner-loop derivative graph
    opt2.zero_grad(set_to_none=True)

    for x, y, q, z in zip(*batch):
        ps = dict(net2.named_parameters())
        for _ in range(2):
            l = F.cross_entropy(functional_call(net2, ps, (x,)), y)
            gs = torch.autograd.grad(l, tuple(ps.values()), create_graph=True)
            ps = {k: p - 0.1 * g for (k, p), g in zip(ps.items(), gs)}
        F.cross_entropy(functional_call(net2, ps, (q,)), z).backward()

    assert torch.isfinite(l1)
    for p1, p2 in zip(net.parameters(), net2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    assert any(not torch.equal(p, before[k]) for k, p in net.named_parameters())
    after = {k: p.detach().clone() for k, p in net.named_parameters()}
    params = adapt_eval(net, xs[0], ys[0], 2, 0.1)
    assert all(torch.equal(p, after[k]) for k, p in net.named_parameters())
    assert any(not torch.equal(p, after[k]) for k, p in params.items())
    with torch.no_grad():
        assert functional_call(net, (params, {}), (xq[0],)).shape == (9, 3)

    for n in (7, 8):
        m = build_model(n)
        count = sum(p.numel() for p in m.parameters())
        assert count == 74880 + 65 * n
        print(f"{n}-way, 64 channels: {count} parameters")

    synthetic = {
        label: [
            (Path(f"class{label}.pcap"), i, f"class{label}.pcap") for i in range(10)
        ]
        for label in (0, 3, 7)
    }
    tr, te, stats = split_flow_references(synthetic, 0.8, 2026)
    tr2, te2, _ = split_flow_references(synthetic, 0.8, 2026)
    for label in synthetic:
        tr_ids = {(str(db), identity) for db, identity, _ in tr[label]}
        te_ids = {(str(db), identity) for db, identity, _ in te[label]}
        assert not tr_ids & te_ids
        assert tr_ids == {(str(db), identity) for db, identity, _ in tr2[label]}
        assert te_ids == {(str(db), identity) for db, identity, _ in te2[label]}
        assert stats[str(label)]["train_flows"] == 8
        assert stats[str(label)]["test_flows"] == 2

    print(
        "PASS: second-order MAML, adaptation, shapes, counts, deterministic flow split"
    )


def main():
    args = parser().parse_args()
    if args.packet_limit is None:
        args.packet_limit = max(256, args.seq_len)
    if args.smoke_test:
        smoke_test()
        return
    if args.height != len(MAML_INPUT_FEATURE_NAMES):
        raise ValueError(
            "MAML adapter uses exactly these input features: "
            + ", ".join(MAML_INPUT_FEATURE_NAMES)
        )
    if args.test_inner_steps is None:
        args.test_inner_steps = args.inner_steps
    if (
        min(
            args.inner_steps,
            args.test_inner_steps,
            args.train_steps,
            args.eval_episodes,
            args.task_num,
            args.channels,
            args.log_every,
            args.q_query,
            args.height,
            args.seq_len,
            args.packet_limit,
        )
        < 1
        or args.warmup < 0
        or args.drop_seq_len < 1
        or not 16 <= args.seq_len <= 1024
        or args.drop_seq_len > args.seq_len
        or args.drop_seq_len > args.packet_limit
        or args.packet_limit < args.seq_len
        or args.packet_limit > 1024
    ):
        raise ValueError(
            "Invalid sizes, packet limits, sequence lengths, or step counts"
        )
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("--train-fraction must be strictly between 0 and 1")
    if args.samples_per_label < 0:
        raise ValueError(
            "--samples-per-label must be nonnegative (0 means all eligible flows)"
        )
    if not 1 <= args.simulation_views_per_flow <= 4:
        raise ValueError("--simulation-views-per-flow must be in [1, 4]")
    if args.tcp_aug and not any([args.nagle, args.shift, args.loss, args.duplication]):
        raise ValueError("--tcp-aug requires at least one simulator flag")
    if not args.data_pcap_dir:
        raise ValueError("--data-pcap-dir is required")

    args.output_dir = str(resolve_output_dir(args.output_dir, exact=args.output_dir_exact))
    start_experiment(
        args.output_dir,
        method="MAML",
        dataset=args.dataset,
        config=vars(args),
        model_input={
            "feature_names": list(MAML_INPUT_FEATURE_NAMES),
            "representation": "hypertor_packet_direction_size_and_relative_time",
            "layout": "NCHW",
            "channels": args.height,
            "sequence_length": args.seq_len,
            "packet_limit": args.packet_limit,
            "normalization": dict(pc.NORMALIZATION),
        },
    )
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())

    logging.basicConfig(level=logging.INFO)
    seed_all(args.seed)
    (
        cfg_train,
        data_train,
        groups_train,
        cfg_test,
        data_test,
        groups_test,
        split_stats,
        split_cache_key,
        split_cache_path,
        test_aug,
    ) = load_split_data(args)

    train_labels, test_labels = (
        parse_labels(args.train_labels),
        parse_labels(args.test_labels),
    )
    tr = sorted(data_train) if train_labels is None else train_labels
    te = sorted(data_test) if test_labels is None else test_labels
    n = args.n_way if args.n_way is not None else min(len(tr), len(te))
    shape = (args.height, args.seq_len)

    apply_adaptive_query(
        args,
        {c: len(np.unique(groups_train[c])) for c in tr},
        {c: len(np.unique(groups_test[c])) for c in te},
        val_fraction=args.val_fraction,
    )
    if min(args.val_every, args.val_episodes, args.val_patience) < 1:
        raise ValueError("Validation intervals, episodes and patience must be positive")
    k_by_class = args.k_shot_by_class or args.k_shot
    q_by_class = args.q_query_by_class or args.q_query
    required_by_class = {
        c: (k_by_class[c] + q_by_class[c])
        if isinstance(k_by_class, dict) and isinstance(q_by_class, dict)
        else args.k_shot + args.q_query
        for c in tr
    }
    fit, fit_groups, clean_fit, clean_groups, val, val_groups = (
        validation.partition_training(
            data_train,
            groups_train,
            tr,
            args.val_fraction,
            args.split_seed,
            required_by_class,
        )
    )
    train_ep = Episodes(
        cfg_train, fit, tr, n, k_by_class, q_by_class, shape, fit_groups
    )
    clean_train_ep = Episodes(
        cfg_test, clean_fit, tr, n, k_by_class, q_by_class, shape, clean_groups
    )
    val_ep = (
        Episodes(cfg_test, val, tr, n, k_by_class, q_by_class, shape, val_groups)
        if args.val_fraction
        else None
    )
    selector = (
        validation.ValidationSelector(args, evaluate, val_ep, device)
        if val_ep is not None
        else None
    )
    update_experiment_data(
        args.output_dir,
        {
            "pcap_root": str(Path(args.data_pcap_dir).expanduser().resolve()),
            "cache_dir": str(Path(args.cache_dir).expanduser().resolve()),
            "pcap_backend": args.pcap_backend,
            "pcap_flow_mode": pc.FLOW_MODE,
            "include_udp": bool(args.include_udp),
            "idle_timeout": args.idle_timeout,
            "active_timeout": getattr(args, "active_timeout", 120),
            "deduplicate": bool(args.deduplicate),
            "split": {
                "protocol": "original_flow_train_test_and_episode_disjoint",
                "train_fraction": args.train_fraction,
                "validation_fraction": args.val_fraction,
                "split_seed": args.split_seed,
                "cache_key": split_cache_key,
                "cache_path": split_cache_path,
                "statistics": split_stats,
                "train_labels": tr,
                "test_labels": te,
                "outer_train_flows": {str(c): len(np.unique(groups_train[c])) for c in tr},
                "fit_flows": {str(c): len(np.unique(clean_groups[c])) for c in tr},
                "fit_rows_including_views": {str(c): len(fit_groups[c]) for c in tr},
                "validation_flows": {str(c): len(np.unique(val_groups[c])) for c in tr},
                "test_flows": {str(c): len(np.unique(groups_test[c])) for c in te},
            },
        },
    )
    selection_config = validation.validation_config(args)
    print(
        "fit/validation original Flows:",
        {c: (len(clean_groups[c]), len(val_groups[c])) for c in tr},
        flush=True,
    )
    test_ep = Episodes(
        cfg_test, data_test, te, n, k_by_class, q_by_class, shape, groups_test
    )
    print(
        "train array counts:",
        {c: len(data_train[c]) for c in tr},
        "test array counts:",
        {c: len(data_test[c]) for c in te},
        "base-flow split:",
        split_stats,
        "N-way:",
        n,
        flush=True,
    )

    seed_all(args.seed)  # cache hit/miss does not change model/sampling RNG
    net = build_model(n, args.channels, args.norm).to(device)
    count = sum(p.numel() for p in net.parameters())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only_checkpoint:
        ckpt = torch.load(
            args.eval_only_checkpoint, map_location="cpu", weights_only=True
        )
        expected = dict(
            n_way=n,
            channels=args.channels,
            norm=args.norm,
            height=args.height,
            seq_len=args.seq_len,
        )
        if ckpt["model_config"] != expected:
            raise ValueError(
                "Checkpoint architecture/shape differs from evaluation config"
            )
        if ckpt.get("split_cache_key") != split_cache_key:
            raise ValueError("Checkpoint was trained on a different Flow cache")
        if ckpt.get("selection_config") != selection_config:
            raise ValueError(
                "Checkpoint training/validation configuration mismatch; retrain"
            )
        if ckpt.get("training_config") != meta_training_config(args):
            raise ValueError(
                "Checkpoint uses a different MAML optimizer/loss/meta-batch protocol; retrain"
            )
        if (
            ckpt.get("train_labels") != tr
            or ckpt.get("test_labels") != te
            or ckpt.get("shuffle_labels_seed") != args.shuffle_labels_seed
        ):
            raise ValueError("Checkpoint class mapping mismatch; retrain")
        net.load_state_dict(ckpt["state_dict"])
        selection = ckpt.get("selection", {})
        seconds = train_mem = None
    else:
        seconds, train_mem = train(net, train_ep, args, device, selector=selector)
        selection = selector.metadata() if selector is not None else {}
        torch.save(
            dict(
                state_dict=net.state_dict(),
                model_config=dict(
                    n_way=n,
                    channels=args.channels,
                    norm=args.norm,
                    height=args.height,
                    seq_len=args.seq_len,
                ),
                split_cache_key=split_cache_key,
                selection_config=selection_config,
                training_config=meta_training_config(args),
                selection=selection,
                train_labels=tr,
                test_labels=te,
                shuffle_labels_seed=args.shuffle_labels_seed,
                split_protocol="original_flow_train_test_and_episode_disjoint",
            ),
            out / "maml.pt",
        )

    seed_all(args.eval_seed)
    clean_train_accuracy = validation.diagnostic_evaluate(
        evaluate, net, clean_train_ep, args, device, args.eval_seed
    )
    result = evaluate(net, test_ep, args, device)
    result.update(
        clean_fit_accuracy_pct=clean_train_accuracy,
        clean_fit_minus_test_accuracy_pct=clean_train_accuracy - result["accuracy_pct"],
        validation_config=selection_config,
        training_config=meta_training_config(args),
        validation=selection,
        fit_flow_counts={str(c): len(clean_groups[c]) for c in tr},
        fit_augmented_row_counts={
            str(c): len(fit_groups[c]) - len(clean_groups[c]) for c in tr
        },
        validation_flow_counts={str(c): len(val_groups[c]) for c in tr},
    )
    result.update(
        method="MAML",
        input_features=list(MAML_INPUT_FEATURE_NAMES),
        input_normalization=dict(pc.NORMALIZATION),
        dataset=args.dataset,
        data_pcap_dir=str(Path(args.data_pcap_dir).expanduser().resolve()),
        n_way=n,
        k_shot=args.k_shot,
        q_query=args.q_query,
        **query_metadata(args),
        train_labels=tr,
        test_labels=te,
        train_tcp_aug=args.tcp_aug,
        test_tcp_aug=False,
        test_augmented_samples=0,
        test_support_augmented=False,
        test_query_augmented=False,
        augmentation_protocol="fit_only_sample_clean_or_augmented_view_clean_validation_and_test",
        train_fraction=args.train_fraction,
        include_udp=bool(args.include_udp),
        pcap_flow_mode=pc.FLOW_MODE,
        pcap_backend=args.pcap_backend,
        idle_timeout=args.idle_timeout,
        active_timeout=getattr(args, "active_timeout", 120),
        deduplicate=args.deduplicate,
        split_seed=args.split_seed,
        split_protocol="original_flow_train_test_and_episode_disjoint",
        episode_protocol="support_query_disjoint_by_original_flow_id",
        split_cache_key=split_cache_key,
        split_cache_path=split_cache_path,
        flow_split=split_stats,
        meta_model_params_m=count / 1e6,
        target_params_m=count / 1e6,
        gpu_hours=seconds / 3600
        if seconds is not None and device.type == "cuda"
        else None,
        training_seconds=seconds,
        train_peak_memory_gb=train_mem,
        peak_memory_gb=train_mem,  # paper: peak training memory per device
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch_version=str(torch.__version__),
        config=vars(args),
    )
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    finish_experiment(out)
    print(json.dumps(result, indent=2, allow_nan=False))

    fields = [
        "meta_model_params_m",
        "target_params_m",
        "gpu_hours",
        "adaptation_ms",
        "query_ms_per_episode",
        "peak_memory_gb",
    ]
    cells = ["N/A" if result[k] is None else f"{result[k]:.4f}" for k in fields]
    row = r"MAML \cite{finn2017model} & " + " & ".join(cells) + r" \\"
    (out / "efficiency_row.tex").write_text(row + "\n")
    print(row)


if __name__ == "__main__":
    main()
