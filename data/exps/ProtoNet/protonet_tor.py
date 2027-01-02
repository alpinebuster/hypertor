"""EasyFSL ProtoNet for HyperTor PCAP episodes.
Uses EasyFSL's negative (unsquared) Euclidean distance. No inner-loop gradient updates.
"""

import argparse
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
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hypertor.core import baseline_validation as validation
from hypertor.core.run_directories import resolve_output_dir
from hypertor.core.experiment_artifacts import (
    finish_experiment,
    start_experiment,
    update_experiment_data,
)
from hypertor.core.episode_capacity import apply_adaptive_query, query_metadata
from hypertor.core.baseline_validation import add_validation_flags
from hypertor.core.flow_episodes import sample_disjoint_flow_episode
from hypertor.core.episode_capacity import count_for_class
from hypertor.core.episode_capacity import required_test_flows
from hypertor.aug.tcp import tor
from hypertor.aug.tcp.tor import TCPSequenceSimulator
from hypertor.core import pcap_cache as pc
from hypertor.core.metrics import class_balanced_accuracy
from hypertor.core.common_ht import DatasetConfig
from hypertor.core.normalization import HyperTransformerBatchNorm2d
from hypertor.core.episode_capacity import rebalance_split_counts
from hypertor.aug.tcp.tor import TCPAugmentationConfig


PROTONET_INPUT_FEATURE_NAMES = pc.HYPERTOR_FEATURE_NAMES


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_encoder(channels=64, norm="batch"):
    # Match the previous MAML convolutional feature extractor, without its linear head
    if norm not in {"running-batch", "group", "batch"}:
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
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())


def build_model(channels=64, norm="batch"):
    from easyfsl.methods.prototypical_networks import PrototypicalNetworks

    return PrototypicalNetworks(
        backbone=build_encoder(channels, norm), use_softmax=False
    )


def clear_episode(net):
    # EasyFSL keeps these as plain tensor attributes. Release per-task graphs/state
    for name in ("prototypes", "support_features", "support_labels"):
        setattr(net, name, torch.empty(0))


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


def _read_protonet_split_cache(path, cache_key, height, seq_len):
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata.get("cache_key") != cache_key:
                raise ValueError("ProtoNet split cache key mismatch")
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
        logging.warning("[PROTONET SPLIT CACHE INVALID] %s: %s; rebuilding", path, exc)
        return None


def _save_protonet_split_cache(path, train, test, train_groups, test_groups, metadata):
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
    """Load one HyperTor PCAP pool, split original flows, then build split caches.

    HyperTor's SQLite raw-flow cache is shared with the other baselines. The
    ProtoNet-specific NumPy cache is built only after splitting original flow
    references, so TCP augmentation views cannot cross the train/test boundary.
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

    # Same raw-cache namespace and lock as HyperTor, LEXNet, MAML and MeTaRockETC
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
        "schema": "protonet-flow-group-disjoint-episodes-paired-train-views-clean-test-v6",
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "skipped_pcaps": skipped_pcaps,
        "raw_cache_version": raw_cache_version,
        "view_cache_version": view_cache_version,
        "normalization": dict(pc.NORMALIZATION),
        "simulator_sha256": simulator_hash,
        "protonet_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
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
        "input_features": list(PROTONET_INPUT_FEATURE_NAMES),
        "numpy_version": np.__version__,
    }
    cache_key = pc._digest(signature)
    split_cache = (
        Path(args.cache_dir).expanduser().resolve()
        / "protonet"
        / args.dataset
        / f"{cache_key}.npz"
    )
    pc.log_pcap_view_hash(cache_key, args.dataset, "protonet/train-test", split_cache)

    cached = _read_protonet_split_cache(
        split_cache, cache_key, args.height, args.seq_len
    )
    if cached is None:
        with pc._build_lock(split_cache.with_suffix(".lock")):
            cached = _read_protonet_split_cache(
                split_cache, cache_key, args.height, args.seq_len
            )
            if cached is None:
                logging.info("[PROTONET SPLIT CACHE MISS] %s", split_cache)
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
                _save_protonet_split_cache(
                    split_cache,
                    train_data,
                    test_data,
                    train_groups,
                    test_groups,
                    metadata,
                )
                cached = (train_data, test_data, train_groups, test_groups, metadata)
                logging.info("[PROTONET SPLIT CACHE SAVE] %s", split_cache)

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
        for y in (ys, yq):
            counts = torch.bincount(y, minlength=self.n_way)
            if y.ndim != 1 or counts.numel() != self.n_way or torch.any(counts < 1):
                raise ValueError(
                    "Every selected episode class must have at least one Support and Query sample"
                )

        return xs, ys, xq, yq


def meta_step(net, optimizer, batch):
    """One EasyFSL-style episodic update (one episode by default)."""
    optimizer.zero_grad(set_to_none=True)
    if len(batch) == 4 and all(torch.is_tensor(item) for item in batch):
        tasks = list(zip(*batch))
    else:
        tasks = batch

    loss, acc = 0.0, 0.0
    for xs, ys, xq, yq in tasks:
        net.process_support_set(xs, ys)
        logits = net(xq)
        # EasyFSL's episodic-training example uses nn.CrossEntropyLoss(), i.e.
        # the sample-mean CE over all Query examples (not per-class reweighting).
        task_loss = F.cross_entropy(logits, yq)
        (task_loss / len(tasks)).backward()
        loss = loss + task_loss.detach() / len(tasks)
        acc = acc + (logits.detach().argmax(dim=1) == yq).float().mean() / len(tasks)
        clear_episode(net)

    optimizer.step()
    return loss, acc


def build_optimizer(net, args):
    """EasyFSL episodic-training reference optimizer: SGD + momentum."""
    return torch.optim.SGD(
        net.parameters(),
        lr=args.meta_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


def build_scheduler(optimizer, args):
    """EasyFSL episodic-training reference MultiStepLR schedule."""
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.scheduler_milestones,
        gamma=args.scheduler_gamma,
    )


def training_config(args):
    return {
        "optimizer": "SGD",
        "learning_rate": float(args.meta_lr),
        "momentum": float(args.momentum),
        "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs),
        "episodes_per_epoch": int(args.episodes_per_epoch),
        "task_num": int(args.task_num),
        "scheduler": "MultiStepLR",
        "scheduler_milestones": [int(x) for x in args.scheduler_milestones],
        "scheduler_gamma": float(args.scheduler_gamma),
        "query_loss": "cross_entropy",
    }


def train(net, episodes, args, device, selector=None):
    net.train()
    opt = build_optimizer(net, args)
    scheduler = build_scheduler(opt, args)
    reset_peak(device)
    t0 = time.perf_counter()
    step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        epoch_losses, epoch_accuracies = [], []
        for _ in range(args.episodes_per_epoch):
            step += 1
            # task_num=1 matches the EasyFSL notebook: one episode per update.
            # Larger values remain available as an explicit episodic gradient batch.
            batch = [to_device(episodes(), device) for _ in range(args.task_num)]
            loss, acc = meta_step(net, opt, batch)
            epoch_losses.append(float(loss.item()))
            epoch_accuracies.append(float(acc.item()) * 100.0)
            if step == 1 or step % args.log_every == 0 or step == args.train_steps:
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{args.train_steps} "
                    f"loss={loss.item():.5f} acc={acc.item() * 100:.2f}% "
                    f"lr={opt.param_groups[0]['lr']:.6g}",
                    flush=True,
                )
            del batch, loss, acc
            if selector is not None and selector.check(net, step):
                stop = True
                break
        print(
            f"epoch={epoch}/{args.epochs} "
            f"loss={statistics.mean(epoch_losses):.5f} "
            f"acc={statistics.mean(epoch_accuracies):.2f}%",
            flush=True,
        )
        if stop:
            break
        scheduler.step()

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
    # Reference BatchNorm uses current-batch moments during both train and eval.
    net.eval()
    sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    adapt_times, query_times, accs, class_balanced_accs = [], [], [], []
    correct_counts, query_counts = [], []

    def one(measured):
        xs, ys, xq, yq = to_device(episodes(), device)
        sync(device)
        start = time.perf_counter()
        with torch.no_grad():
            net.process_support_set(xs, ys)

        sync(device)
        middle = time.perf_counter()
        with torch.no_grad():
            logits = net(xq)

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

        clear_episode(net)

    for _ in range(args.warmup):
        one(False)

    seed_all(args.eval_seed)
    reset_peak(device)
    for _ in range(args.eval_episodes):
        one(True)

    sync(device)
    mem = peak(device)
    # EasyFSL's evaluate() aggregates all correct predictions and all Query
    # samples, rather than averaging class accuracies or task accuracies.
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
    p.add_argument("--output-dir", default="./protonet_results")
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
        choices=["group", "batch", "running-batch"],
        default="batch",
        help=(
            "Default HyperTransformer BatchNorm uses current-batch moments in "
            "train and eval; GroupNorm and running-stat eval are ablations."
        ),
    )
    p.add_argument("--meta-lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument(
        "--target-count",
        choices=["effective", "learned"],
        default="effective",
        help="Effective = shared encoder + N*D prototype scalars; learned = shared encoder only.",
    )
    p.add_argument("--task-num", type=int, default=1)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--episodes-per-epoch", type=int, default=500)
    p.add_argument(
        "--scheduler-milestones", type=int, nargs="+", default=[120, 160]
    )
    p.add_argument("--scheduler-gamma", type=float, default=0.1)
    p.add_argument(
        "--train-steps",
        type=int,
        default=None,
        help="Deprecated compatibility override: run this many episodes in one epoch.",
    )
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-only-checkpoint")

    add_validation_flags(p)
    # If not explicitly set, validate once per epoch (episodes_per_epoch).
    p.set_defaults(val_every=None, val_episodes=100)

    return p


def smoke_test():
    torch.set_num_threads(1)
    seed_all(1)

    try:
        net = build_model(64)
        backend = "installed EasyFSL"
    except ImportError as exc:
        # Test-only stand-in
        print(f"EasyFSL unavailable ({exc}); using a synthetic-test reference only.")

        class Reference(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = build_encoder(64)

            def process_support_set(self, x, y):
                self.support_features = self.backbone(x)
                self.support_labels = y
                self.prototypes = torch.stack(
                    [
                        self.support_features[y == c].mean(0)
                        for c in y.unique(sorted=True)
                    ]
                )

            def forward(self, x):
                return -torch.cdist(self.backbone(x), self.prototypes)

        net = Reference()
        backend = "reference only"

    count = sum(p.numel() for p in net.parameters())
    assert count == 74880
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for n in (7, 8):
        xs = torch.randn(n * 5, 1, 3, 32)
        ys = torch.arange(n).repeat(5)
        xq = torch.randn(n * 15, 1, 3, 32)
        yq = torch.arange(n).repeat(15)
        before = [p.detach().clone() for p in net.parameters()]
        loss, acc = meta_step(net, opt, tuple(x.unsqueeze(0) for x in (xs, ys, xq, yq)))
        assert torch.isfinite(loss) and any(
            not torch.equal(p, q) for p, q in zip(net.parameters(), before)
        )

        net.eval()
        before = [p.detach().clone() for p in net.parameters()]
        with torch.no_grad():
            net.process_support_set(xs, ys)
            expected = torch.stack(
                [net.backbone(xs)[ys == i].mean(0) for i in range(n)]
            )
            torch.testing.assert_close(net.prototypes, expected)
            logits = net(xq)
            assert logits.shape == (15 * n, n)
            torch.testing.assert_close(logits, -torch.cdist(net.backbone(xq), expected))
            net.process_support_set(xs + 0.5, ys.roll(1))
            assert not torch.allclose(net.prototypes, expected)
            assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before))

        clear_episode(net)
        print(
            f"{n}-way: encoder={count}, prototypes={n * 64}, effective target={count + n * 64}"
        )
        net.train()

    args = SimpleNamespace(warmup=1, eval_seed=2, eval_episodes=2)
    metrics = evaluate(net, lambda: (xs, ys, xq, yq), args, torch.device("cpu"))
    assert metrics["adaptation_ms"] >= 0 and metrics["query_ms_per_episode"] >= 0
    assert metrics["eval_peak_memory_gb"] is None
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
        f"PASS ({backend}): training, prototype means, distance logits, task reset, "
        "parameter counts, evaluation timing, deterministic flow split"
    )


def main():
    args = parser().parse_args()
    if args.packet_limit is None:
        args.packet_limit = max(256, args.seq_len)
    if args.smoke_test:
        smoke_test()
        return
    if args.train_steps is not None:
        if args.train_steps < 1:
            raise ValueError("--train-steps must be positive")
        # Preserve old command lines while steering new runs to the reference
        # epoch/scheduler protocol.
        args.epochs = 1
        args.episodes_per_epoch = args.train_steps
        args.scheduler_milestones = []
    args.train_steps = args.epochs * args.episodes_per_epoch
    if args.val_every is None:
        args.val_every = args.episodes_per_epoch
    if args.height != len(PROTONET_INPUT_FEATURE_NAMES):
        raise ValueError(
            "ProtoNet adapter uses exactly these input features: "
            + ", ".join(PROTONET_INPUT_FEATURE_NAMES)
        )
    if (
        min(
            args.epochs,
            args.episodes_per_epoch,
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
    if (
        args.meta_lr <= 0
        or args.momentum < 0
        or args.weight_decay < 0
        or args.scheduler_gamma <= 0
        or any(m <= 0 or m >= args.epochs for m in args.scheduler_milestones)
        or sorted(args.scheduler_milestones) != args.scheduler_milestones
    ):
        raise ValueError("Invalid ProtoNet optimizer or scheduler configuration")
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
        method="ProtoNet",
        dataset=args.dataset,
        config=vars(args),
        model_input={
            "feature_names": list(PROTONET_INPUT_FEATURE_NAMES),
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
    # Fail early if EasyFSL is not importable, before expensive PCAP work
    # Used by `smoke_test` (catch `ImportError`)
    from easyfsl.methods.prototypical_networks import PrototypicalNetworks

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
    net = build_model(args.channels, args.norm).to(device)
    count = sum(p.numel() for p in net.parameters())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_config = dict(
        channels=args.channels,
        norm=args.norm,
        height=args.height,
        seq_len=args.seq_len,
    )
    current_training_config = training_config(args)

    if args.eval_only_checkpoint:
        ckpt = torch.load(
            args.eval_only_checkpoint, map_location="cpu", weights_only=True
        )
        if ckpt.get("model_config") != model_config:
            raise ValueError(
                "Checkpoint architecture/shape differs from evaluation config"
            )
        if ckpt.get("split_cache_key") != split_cache_key:
            raise ValueError(
                "Checkpoint was trained with a different Flow split/cache; "
                "use the matching split or train a new checkpoint"
            )
        if ckpt.get("selection_config") != selection_config:
            raise ValueError(
                "Checkpoint training/validation configuration mismatch; retrain"
            )
        if ckpt.get("training_config") != current_training_config:
            raise ValueError(
                "Checkpoint uses a different ProtoNet optimizer/episode schedule; retrain"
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
                model_config=model_config,
                split_cache_key=split_cache_key,
                selection_config=selection_config,
                training_config=current_training_config,
                selection=selection,
                train_labels=tr,
                test_labels=te,
                shuffle_labels_seed=args.shuffle_labels_seed,
                split_protocol="original_flow_train_test_and_episode_disjoint",
            ),
            out / "protonet.pt",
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
        training_config=current_training_config,
        validation=selection,
        fit_flow_counts={str(c): len(clean_groups[c]) for c in tr},
        fit_augmented_row_counts={
            str(c): len(fit_groups[c]) - len(clean_groups[c]) for c in tr
        },
        validation_flow_counts={str(c): len(val_groups[c]) for c in tr},
    )
    result.update(
        method="ProtoNet",
        input_features=list(PROTONET_INPUT_FEATURE_NAMES),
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
        target_params_m=(
            count + n * args.channels if args.target_count == "effective" else count
        )
        / 1e6,
        target_learned_params_m=count / 1e6,
        target_effective_params_m=(count + n * args.channels) / 1e6,
        prototype_scalars=n * args.channels,
        embedding_dim=args.channels,
        prototype_params_m=n * args.channels / 1e6,
        target_count_protocol=args.target_count,
        distance="negative_unsquared_euclidean",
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
    row = r"ProtoNet \cite{snell2017prototypical} & " + " & ".join(cells) + r" \\"
    (out / "efficiency_row.tex").write_text(row + "\n")
    print(row)


if __name__ == "__main__":
    main()
