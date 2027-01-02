"""MetaRockETC on HyperTor raw-flow cache with deterministic flow-level split."""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import platform
import random
import statistics
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numba
import torch
from torch import nn
from torch.nn import functional as F

from few_shot_learning_system import MAMLFewShotClassifier

from hypertor.core import baseline_validation as validation
from hypertor.core.run_directories import resolve_output_dir
from hypertor.core.experiment_artifacts import (
    finish_experiment,
    start_experiment,
    update_experiment_data,
)
from hypertor.core.metrics import class_balanced_accuracy
from hypertor.core.episode_capacity import apply_adaptive_query, query_metadata
from hypertor.core.baseline_validation import add_validation_flags
from hypertor.core.episode_capacity import count_for_class
from hypertor.core.flow_episodes import sample_disjoint_flow_episode
from hypertor.core.episode_capacity import required_test_flows
from hypertor.aug.tcp import tor
from hypertor.aug.tcp.tor import TCPSequenceSimulator
from hypertor.core import pcap_cache as pc
from hypertor.core.common_ht import DatasetConfig
from hypertor.core.episode_capacity import rebalance_split_counts
from hypertor.aug.tcp.tor import TCPAugmentationConfig
from feature_views import (
    METAROCKETC_INPUT_FEATURE_NAMES,
    metarocketc_feature_view,
)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _read_metarocketc_split_cache(path, cache_key, height, seq_len):
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata.get("cache_key") != cache_key:
                raise ValueError("MeTaRockETC split cache key mismatch")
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
        logging.warning(
            "[METAROCKETC SPLIT CACHE INVALID] %s: %s; rebuilding", path, exc
        )
        return None


def _save_metarocketc_split_cache(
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


def _metarocketc_build_arrays(
    selected, augmentation, simulator_class, *, view_index=0
):
    """Build native two-channel MeTaRockETC arrays from raw cached packet rows.

    HyperTor's SQLite cache is used only to retrieve raw packet records and
    source-Flow identity.  This path intentionally bypasses pcap_cache's
    normalized 15-feature model view and its inverse transform.
    """
    enabled = any(
        getattr(augmentation, name)
        for name in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    )
    if (
        isinstance(view_index, bool)
        or not isinstance(view_index, (int, np.integer))
        or view_index < 0
    ):
        raise ValueError("view_index must be a nonnegative integer")
    view_index = int(view_index)
    first, last = (int(value) for value in augmentation.simulation_seeds)
    seed_count = last - first + 1
    if seed_count < 1:
        raise ValueError("simulation_seeds must be an inclusive increasing range")

    simulator = (
        simulator_class(dataclasses.replace(augmentation, seed=None))
        if enabled
        else None
    )
    arrays, provenance, counts = {}, {}, {}

    for label, references in selected.items():
        loaded = [
            pc._load_sequence_and_protocol(database, identity)
            for database, identity, _ in references
        ]
        sequences = [sequence for sequence, _ in loaded]
        protocols = [protocol for _, protocol in loaded]
        base_ids = [
            f"{database.resolve()}:{identity}"
            for database, identity, _ in references
        ]
        sources = [source for _, _, source in references]

        if not sequences:
            raise ValueError(f"class {label} has no selected raw Flows")

        samples = [
            metarocketc_feature_view(
                sequence,
                augmentation.target_seq_len,
                direction_index=pc.FEATURE_INDEX["pkt_dir_seq"],
                packet_length_index=pc.FEATURE_INDEX["pkt_len_seq"],
                timestamp_index=pc.FEATURE_INDEX["pkt_usec_seq"],
            )
            for sequence in sequences
        ]
        seeds = [-1] * len(samples)
        augmented_indices = []

        if enabled:
            tcp_indices = np.asarray(
                [i for i, protocol in enumerate(protocols) if protocol == 6],
                dtype=np.int64,
            )
            requested = augmentation.simulation_samples_perclass
            take = (
                len(tcp_indices)
                if requested is None or requested <= 0
                else min(int(requested), len(tcp_indices))
            )
            if take:
                selection_seed = int(
                    pc._digest(
                        [
                            augmentation.seed,
                            int(label),
                            base_ids,
                            "tcp-source-selection-v3",
                        ]
                    )[:8],
                    16,
                )
                selection_rng = np.random.default_rng(selection_seed)
                selected_tcp = np.sort(
                    selection_rng.choice(tcp_indices, size=take, replace=False)
                )

                for index in selected_tcp.tolist():
                    seed_token = int(
                        pc._digest(
                            [base_ids[index], int(label), "tcp-view-seed-v3"]
                        )[:8],
                        16,
                    )
                    seed = first + (seed_token % seed_count)
                    seed_material = [seed, augmentation.seed, base_ids[index]]
                    if view_index:
                        seed_material.append(view_index)
                    derived = int(pc._digest(seed_material)[:8], 16)

                    with pc._isolated_seed(derived):
                        kwargs = {}
                        if augmentation.simulate_nagle:
                            database, identity, _ = references[index]
                            kwargs["tcp_header_bytes"] = pc._load_tcp_headers(
                                database, identity
                            )
                        sample = simulator.augment_tcp_sequence(
                            sequences[index], **kwargs
                        )

                    if (
                        sample.ndim != 2
                        or sample.shape[0] != sequences[index].shape[0]
                        or sample.shape[1] != augmentation.target_seq_len
                        or not np.isfinite(sample).all()
                    ):
                        raise ValueError(
                            "TCP simulator returned an invalid raw packet sequence"
                        )

                    samples[index] = metarocketc_feature_view(
                        sample,
                        augmentation.target_seq_len,
                        direction_index=pc.FEATURE_INDEX["pkt_dir_seq"],
                        packet_length_index=pc.FEATURE_INDEX["pkt_len_seq"],
                        timestamp_index=pc.FEATURE_INDEX["pkt_usec_seq"],
                    )
                    seeds[index] = seed
                    augmented_indices.append(index)

        arrays[label] = np.stack(samples, axis=0)[:, None, :, :]
        provenance[f"base_id_{label}"] = np.asarray(base_ids, dtype=str)
        provenance[f"source_{label}"] = np.asarray(sources, dtype=str)
        provenance[f"seed_{label}"] = np.asarray(seeds, dtype=np.int64)
        provenance[f"protocol_{label}"] = np.asarray(protocols, dtype=np.uint8)
        counts[str(label)] = {
            "base": len(sequences),
            "augmented": len(augmented_indices),
            "unique_augmented_sources": len(augmented_indices),
            "total_rows": len(samples),
        }

    return arrays, provenance, counts


def _metarocketc_build_training_views(
    selected, augmentation, clean_config, simulator_class, *, views_per_flow=1
):
    """Retain clean rows and append deterministic native-feature TCP views."""
    if (
        isinstance(views_per_flow, bool)
        or not isinstance(views_per_flow, (int, np.integer))
        or not 1 <= views_per_flow <= 4
    ):
        raise ValueError("views_per_flow must be an integer in [1, 4]")

    clean, provenance, counts = _metarocketc_build_arrays(
        selected, clean_config, simulator_class
    )
    enabled = any(
        getattr(augmentation, name)
        for name in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    )
    if not enabled:
        return clean, provenance, counts

    augmented_views = [
        _metarocketc_build_arrays(
            selected, augmentation, simulator_class, view_index=view_index
        )
        for view_index in range(int(views_per_flow))
    ]

    for label in clean:
        key = f"base_id_{label}"
        augmented_rows = []
        augmented_provenance = {
            prefix: [] for prefix in ("base_id", "source", "seed", "protocol")
        }
        selected_mask = None
        latest_counts = None

        for augmented, aug_provenance, aug_counts in augmented_views:
            if not np.array_equal(provenance[key], aug_provenance[key]):
                raise RuntimeError("Clean and simulated Flow IDs differ")
            mask = aug_provenance[f"seed_{label}"] >= 0
            if selected_mask is None:
                selected_mask = mask
            elif not np.array_equal(selected_mask, mask):
                raise RuntimeError(
                    "Augmentation variants selected different source Flows"
                )
            augmented_rows.append(augmented[label][mask])
            for prefix in augmented_provenance:
                augmented_provenance[prefix].append(
                    aug_provenance[f"{prefix}_{label}"][mask]
                )
            latest_counts = aug_counts[str(label)]

        clean[label] = np.concatenate((clean[label], *augmented_rows), axis=0)
        for prefix, pieces in augmented_provenance.items():
            name = f"{prefix}_{label}"
            provenance[name] = np.concatenate((provenance[name], *pieces), axis=0)

        unique_sources = int(np.count_nonzero(selected_mask))
        counts[str(label)] = dict(
            latest_counts,
            augmented=unique_sources,
            unique_augmented_sources=unique_sources,
            augmented_views=unique_sources * int(views_per_flow),
            views_per_source=int(views_per_flow),
            total_rows=len(clean[label]),
        )

    return clean, provenance, counts


def load_split_data(args):
    """Extract one PCAP pool through HyperTor raw cache, then split by flow ID.

    Raw SQLite flow caches are shared with HyperTor, LEXNet, and MAML. The split-specific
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
        "feature_views_sha256": pc._file_sha256(
            Path(__file__).with_name("feature_views.py")
        ),
        "schema": "metarocketc-native-raw-packet-two-channel-flow-disjoint-v7",
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "skipped_pcaps": skipped_pcaps,
        "raw_cache_version": raw_cache_version,
        "simulator_sha256": simulator_hash,
        "metarocketc_script_sha256": hashlib.sha256(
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
        "input_features": list(METAROCKETC_INPUT_FEATURE_NAMES),
        "raw_packet_fields": [
            "packet_direction",
            "ip_packet_length_bytes",
            "relative_timestamp_us",
        ],
        "raw_field_indices": {
            name: int(pc.FEATURE_INDEX[name])
            for name in ("pkt_dir_seq", "pkt_len_seq", "pkt_usec_seq")
        },
        "feature_transform": "signed_packet_length_and_first_difference_of_relative_timestamp_seconds",
        "numpy_version": np.__version__,
    }
    cache_key = pc._digest(signature)
    split_cache = (
        Path(args.cache_dir).expanduser().resolve()
        / "metarocketc"
        / args.dataset
        / f"{cache_key}.npz"
    )
    pc.log_pcap_view_hash(cache_key, args.dataset, "metarocketc/train-test", split_cache)

    cached = _read_metarocketc_split_cache(
        split_cache, cache_key, args.height, args.seq_len
    )
    if cached is None:
        with pc._build_lock(split_cache.with_suffix(".lock")):
            cached = _read_metarocketc_split_cache(
                split_cache, cache_key, args.height, args.seq_len
            )
            if cached is None:
                logging.info("[METAROCKETC SPLIT CACHE MISS] %s", split_cache)
                train_arrays, train_provenance, train_aug_counts = (
                    _metarocketc_build_training_views(
                        train_selected,
                        train_aug,
                        test_aug,
                        TCPSequenceSimulator,
                        views_per_flow=args.simulation_views_per_flow,
                    )
                )
                test_arrays, test_provenance, test_aug_counts = (
                    _metarocketc_build_arrays(
                        test_selected, test_aug, TCPSequenceSimulator
                    )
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
                # These are already native [N, 1, 2, T] MeTaRockETC inputs.
                train_data = {
                    int(label): np.asarray(array, dtype=np.float32)
                    for label, array in train_arrays.items()
                }
                test_data = {
                    int(label): np.asarray(array, dtype=np.float32)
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
                _save_metarocketc_split_cache(
                    split_cache,
                    cache_key,
                    train_data,
                    test_data,
                    train_groups,
                    test_groups,
                    metadata,
                )
                cached = (train_data, test_data, train_groups, test_groups, metadata)
                logging.info("[METAROCKETC SPLIT CACHE SAVE] %s", split_cache)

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
        if not 1 <= n_way <= len(labels) <= 8:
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


# Upstream uses NumPy and Numba RNGs. Keep its NumPy RNG separate from
# TaskGenerator's global RNG so feature extraction does not alter episode sampling
class RocketRNG:
    def __init__(self, seed):
        self.state = np.random.RandomState(seed).get_state()

    @contextlib.contextmanager
    def use(self):
        old = np.random.get_state()
        np.random.set_state(self.state)
        try:
            yield
        finally:
            self.state = np.random.get_state()
            np.random.set_state(old)


@numba.njit
def seed_numba(seed):
    np.random.seed(seed)


def seed_rocket(seed, threads):
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    seed_numba(seed)
    return RocketRNG(seed)


@contextlib.contextmanager
def fixed_episode_features(model, task):
    """Use one MultiRocket feature coordinate system for all inner updates.

    Keep MeTaRockETC's existing transductive protocol (unlabeled Query input).
    ReferenceModel has no rocket and follows its original path.
    """
    classifier = model.classifier
    if not hasattr(classifier, "rocket"):
        yield
        return
    xs, _, xq, _ = input_episode(task)
    # Reset Numba's independent RNG from this episode's isolated NumPy RNG.
    # Validation therefore cannot change the next training episode's kernels.
    seed_numba(int(np.random.randint(0, 2**31 - 1)))
    with torch.no_grad():
        classifier._episode_features = classifier.rocket.fit(
            torch.cat((xs, xq), 0), classifier.device
        )
    try:
        yield
    finally:
        del classifier._episode_features


def build_model(n, args, device):
    cfg = SimpleNamespace(
        batch_size=args.task_num,
        use_cuda=device.type == "cuda",
        seed=args.seed,
        # The upstream traffic config names this backbone "4-CONV"; the
        # upstream MAML wrapper routes every non-ResNet12 choice to its MLP.
        backbone="4-CONV",
        num_classes_per_set=n,
        num_features=args.num_features,
        num_filters=args.channels,
        num_stages=args.num_stages,
        verbose=0,
        norm_layer="batch_norm",
        per_step_bn_statistics=False,
        learnable_bn_gamma=True,
        learnable_bn_beta=True,
        enable_inner_loop_optimizable_bn_params=False,
        init_inner_loop_learning_rate=args.inner_lr,
        init_inner_loop_weight_decay=args.inner_weight_decay,
        number_of_training_steps_per_iter=args.inner_steps,
        learnable_per_layer_per_step_inner_loop_learning_rate=False,
        alfa=args.alfa,
        random_init=False,
        meta_loss=True,
        meta_learning_rate=args.meta_lr,
        min_learning_rate=args.min_meta_lr,
        total_epochs=max(1, math.ceil(args.train_steps / args.iterations_per_epoch)),
        multi_step_loss_num_epochs=max(1, args.multi_step_loss_steps),
    )
    # Upstream `build_network` needs at least two dummy samples for batch norm
    model = MAMLFewShotClassifier((2, args.height, args.seq_len), device, cfg).to(
        device
    )
    model.device = device

    if isinstance(model.classifier, nn.DataParallel):
        raise RuntimeError("Single GPU only")
    # Upstream retains a dummy activation used only for reset_clf shape lookup.
    if hasattr(model.classifier, "out"):
        model.classifier.out = model.classifier.out.detach()

    return model


def weights(model, module):
    return {
        k: v.unsqueeze(0)
        for k, v in model.get_inner_loop_parameter_dict(
            module.named_parameters()
        ).items()
    }


def input_episode(task):
    xs, ys, xq, yq = task
    if xs.ndim != 4 or xq.ndim != 4 or xs.shape[1] != 1 or xq.shape[1] != 1:
        raise ValueError("Expected [B,1,H,T]")
    return xs.squeeze(1).contiguous(), ys, xq.squeeze(1).contiguous(), yq


def adapt_step(model, ps, xs, ys, xq, step, second_order, meta_s, meta_q):
    # No query labels are supplied. The upstream query loss uses only predictions.
    loss, _, _ = model.net_forward(
        x=xs,
        y=ys,
        weights=ps,
        backup_running_statistics=False,
        training=True,
        num_step=step,
        x_t=xq,
        meta_loss_weights=meta_s,
        meta_query_loss_weights=meta_q,
    )
    grads = torch.autograd.grad(loss, tuple(ps.values()), create_graph=second_order)
    alpha, beta = {}, {}

    if model.args.alfa:
        state = torch.stack([p.mean() for p in ps.values()] + [g.mean() for g in grads])
        a, b = model.update_rule_learner(state).chunk(2)
        alpha, beta = dict(zip(ps, a)), dict(zip(ps, b))

    # Avoid upstream `zero_grad` on non-leaf tensors (unnecessary). Same update rule
    updated = model.inner_loop_optimizer.update_params(
        names_weights_dict={k: v[0] for k, v in ps.items()},
        names_grads_wrt_params_dict={k: g.sum(0) for k, g in zip(ps, grads)},
        generated_alpha_params=alpha,
        generated_beta_params=beta,
        num_step=step,
    )

    return {k: v.unsqueeze(0) for k, v in updated.items()}


def classify(model, ps, xs, xq, step):
    # The per-episode MultiRocket features are fixed by fixed_episode_features.
    # Keep the joint batch for the original transductive normalization.
    return model.classifier.forward(
        x=torch.cat((xs, xq), 0),
        params=ps,
        training=True,
        backup_running_statistics=False,
        num_step=step,
    )


def task_loss(model, task, args, update_idx):
    with fixed_episode_features(model, task):
        return _task_loss(model, task, args, update_idx)


def _task_loss(model, task, args, update_idx):
    xs, ys, xq, yq = input_episode(task)
    ps = weights(model, model.classifier)
    ms, mq = weights(model, model.meta_loss), weights(model, model.meta_query_loss)
    second = update_idx > args.first_order_steps
    # With first-order training, meta-loss gradients through adaptation are absent
    # Default is second order from the first update
    use_msl = update_idx <= args.multi_step_loss_steps
    j = args.inner_steps
    coeff = np.full(j, 1.0 / j)
    if use_msl:
        progress = (update_idx - 1) / max(1, args.multi_step_loss_steps)
        coeff[:-1] = np.maximum(0.03 / j, (1 - progress) / j)
        coeff[-1] = 1 - coeff[:-1].sum()

    total = 0.0
    for step in range(j):
        ps = adapt_step(model, ps, xs, ys, xq, step, second, ms, mq)
        if use_msl or step == j - 1:
            logits = classify(model, ps, xs, xq, step)
            query = logits[len(xs) :]
            loss = (
                F.cross_entropy(logits, torch.cat((ys, yq)))
                if args.outer_loss == "joint"
                else F.cross_entropy(query, yq)
            )
            total = total + (float(coeff[step]) if use_msl else 1.0) * loss

    return total, (query.argmax(1) == yq).float().mean()


def train(model, episodes, args, device, rng, selector=None):
    model.train()
    opt = model.optimizer
    reset_peak(device)
    t0 = time.perf_counter()
    with open(os.devnull, "w") as sink:
        for i in range(1, args.train_steps + 1):
            opt.zero_grad(set_to_none=True)
            loss_avg = acc_avg = 0.0
            for _ in range(args.task_num):
                task = to_device(episodes(), device)
                with rng.use(), contextlib.redirect_stdout(sink):
                    loss, acc = task_loss(model, task, args, i)
                    (loss / args.task_num).backward()

                loss_avg += loss.detach() / args.task_num
                acc_avg += acc.detach() / args.task_num
                del task, loss, acc

            opt.step()
            # Upstream advances its cosine scheduler once per epoch (100
            # meta-updates in the traffic-specific MeTAL_ALFA configuration).
            if i % args.iterations_per_epoch == 0 or i == args.train_steps:
                model.scheduler.step()
            if i == 1 or i % args.log_every == 0 or i == args.train_steps:
                if not torch.isfinite(loss_avg):
                    raise FloatingPointError("Non-finite training loss")

                print(
                    f"step={i} loss={loss_avg.item():.5f} acc={acc_avg.item() * 100:.2f}%",
                    flush=True,
                )
            if selector is not None and selector.check(model, i):
                break

    if selector is not None:
        selector.restore(model)

    sync(device)
    elapsed, mem = time.perf_counter() - t0, peak(device)
    if selector is not None and mem is not None:
        mem = max(mem, selector.peak)
    opt.zero_grad(set_to_none=True)
    # Evaluation memory should not contain the training Adam moments
    opt.state.clear()

    return elapsed, mem


def eval_episode(model, task, args, device):
    sync(device)
    start = time.perf_counter()
    with fixed_episode_features(model, task):
        return _eval_episode(model, task, args, device, start)


def _eval_episode(model, task, args, device, start):
    xs, ys, xq, yq = input_episode(task)
    with torch.enable_grad():
        ps = {
            k: v.detach().requires_grad_(True)
            for k, v in weights(model, model.classifier).items()
        }
        ms = {k: v.detach() for k, v in weights(model, model.meta_loss).items()}
        mq = {k: v.detach() for k, v in weights(model, model.meta_query_loss).items()}

        for step in range(args.test_inner_steps):
            ps = adapt_step(model, ps, xs, ys, xq, step, False, ms, mq)
            ps = {k: v.detach().requires_grad_(True) for k, v in ps.items()}

    sync(device)
    middle = time.perf_counter()
    with torch.no_grad():
        logits = classify(model, ps, xs, xq, args.test_inner_steps - 1)[len(xs) :]

    sync(device)
    end = time.perf_counter()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite evaluation logits")

    return (
        (middle - start) * 1000.0,
        (end - middle) * 1000.0,
        class_balanced_accuracy(logits, yq).item() * 100.0,
        (logits.argmax(1) == yq).float().mean().item() * 100.0,
    )


def evaluate(model, episodes, args, device, reference=False):
    model.eval()
    seed_all(args.eval_seed)
    rng = (
        RocketRNG(args.eval_seed)
        if reference
        else seed_rocket(args.eval_seed, args.numba_threads)
    )
    with open(os.devnull, "w") as sink:

        def one():
            task = to_device(episodes(), device)
            with rng.use(), contextlib.redirect_stdout(sink):
                return eval_episode(model, task, args, device)

        for _ in range(args.warmup):
            one()

        seed_all(args.eval_seed)
        rng = (
            RocketRNG(args.eval_seed)
            if reference
            else seed_rocket(args.eval_seed, args.numba_threads)
        )
        reset_peak(device)
        rows = [one() for _ in range(args.eval_episodes)]

    a, q, acc, micro = map(list, zip(*rows))
    std = statistics.stdev(acc) if len(acc) > 1 else 0.0

    return dict(
        accuracy_pct=statistics.mean(acc),
        micro_accuracy_pct=statistics.mean(micro),
        episode_accuracy_std_pct=std,
        episode_accuracy_ci95_approx_pct=1.96 * std / math.sqrt(len(acc)),
        adaptation_ms=statistics.mean(a),
        query_ms_per_episode=statistics.mean(q),
        adaptation_p50_ms=statistics.median(a),
        query_p50_ms=statistics.median(q),
        adaptation_p95_ms=float(np.percentile(a, 95)),
        query_p95_ms=float(np.percentile(q, 95)),
        eval_peak_memory_gb=peak(device),
    )


def count_params(model):
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    meta, target = count(model), count(model.classifier)
    return dict(
        meta_model_params_m=meta / 1e6,
        target_params_m=target / 1e6,
        meta_aux_params_m=(meta - target) / 1e6,
        meta_model_registered_scalars_m=sum(p.numel() for p in model.parameters())
        / 1e6,
        target_registered_scalars_m=sum(
            p.numel() for p in model.classifier.parameters()
        )
        / 1e6,
        support_meta_loss_params=count(model.meta_loss),
        query_meta_loss_params=count(model.meta_query_loss),
        support_loss_adapter_params=count(model.meta_loss_adapter),
        query_loss_adapter_params=count(model.meta_query_loss_adapter),
        inner_optimizer_params=count(model.inner_loop_optimizer),
        alfa_params=count(model.update_rule_learner) if model.args.alfa else 0,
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
    p.add_argument("--output-dir", default="./metarocketc_results")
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
    p.add_argument(
        "--height",
        type=int,
        default=2,
        help="Fixed MeTaRockETC input channels: signed packet size and packet IAT.",
    )
    p.add_argument("--seq-len", "--seqlen", dest="seq_len", type=int, default=40)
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
    p.add_argument("--n-way", type=int, default=5)
    p.add_argument("--k-shot", type=int, choices=[5, 10, 20], default=5)
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument("--channels", type=int, default=128, help="MLP hidden width")
    p.add_argument(
        "--num-features",
        type=int,
        default=50000,
        help="Requested MultiRocket feature count (actual width rounded by upstream)",
    )
    p.add_argument("--num-stages", type=int, default=4)
    p.add_argument("--alfa", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--inner-weight-decay", type=float, default=5e-4)
    p.add_argument("--numba-threads", type=int, default=4)
    p.add_argument(
        "--first-order-steps",
        type=int,
        default=0,
        help="Optional first-order warmup; then full second-order",
    )
    p.add_argument(
        "--multi-step-loss-steps",
        type=int,
        default=0,
        help="Optional linearly decaying multi-step outer-loss schedule",
    )
    p.add_argument("--min-meta-lr", type=float, default=0.001)
    p.add_argument(
        "--outer-loss",
        choices=["joint", "query"],
        default="joint",
        help="joint reproduces upstream support+query outer CE",
    )
    p.add_argument(
        "--reference-smoke-test",
        action="store_true",
        help="Test the driver without upstream imports; not a MeTaRockETC test",
    )
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--test-inner-steps", type=int, default=None)
    p.add_argument("--inner-lr", type=float, default=0.01)
    p.add_argument("--meta-lr", type=float, default=0.001)
    p.add_argument("--task-num", type=int, default=2)
    p.add_argument("--train-steps", type=int, default=10000)
    p.add_argument("--iterations-per-epoch", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-only-checkpoint")

    add_validation_flags(p)
    # The traffic-specific upstream config uses a 60/20/20 Train/Val/Test split
    # and fixed K/Q episodes. With outer Train=80%, Val=25% of Train gives 60/20/20.
    p.set_defaults(adaptive_query=False, val_fraction=0.25, val_every=100, val_episodes=50)

    return p


def smoke_test(args, reference=False):
    torch.set_num_threads(1)
    seed_all(7)

    args.inner_steps = args.test_inner_steps = 2
    args.height, args.seq_len = 2, 32
    args.num_features = 672
    args.channels = 8
    args.num_stages = 2
    args.train_steps = 2
    args.task_num = 1
    args.eval_episodes = 2
    args.warmup = 1
    args.first_order_steps = 0
    device = torch.device("cpu") if reference else torch.device(args.device)

    if device.type == "cuda":
        torch.cuda.set_device(device)
    if not reference and torch.cuda.device_count() > 1:
        raise RuntimeError("Expose one GPU")
    if not reference and device.type == "cpu" and torch.cuda.is_available():
        raise RuntimeError("Hide GPUs for CPU test")

    for n in (5, 7, 8):
        rng = RocketRNG(7) if reference else seed_rocket(7, args.numba_threads)
        model = (
            ReferenceModel(n, args).to(device)
            if reference
            else build_model(n, args, device)
        )

        def episodes():
            return (
                torch.randn(n * 2, 1, 2, 32),
                torch.arange(n).repeat(2),
                torch.randn(n * 3, 1, 2, 32),
                torch.arange(n).repeat(3),
            )

        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        train(model, episodes, args, device, rng)

        assert any(
            not torch.equal(p, before[k])
            for k, p in model.classifier.named_parameters(prefix="classifier")
        )
        assert any(
            not torch.equal(p, before[k])
            for k, p in model.meta_loss.named_parameters(prefix="meta_loss")
        )
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        result = evaluate(model, episodes, args, device, reference)
        assert all(torch.equal(v, before[k]) for k, v in model.named_parameters())
        assert 0 <= result["accuracy_pct"] <= 100
        print(f"{n}-way: {count_params(model)}")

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
        "PASS: "
        + ("reference driver only" if reference else "upstream model")
        + " synthetic 5/7/8-way training/evaluation and deterministic flow split"
    )


class ReferenceModel(nn.Module):
    # Only for validating the driver when upstream code is not installed
    class Base(nn.Linear):
        def forward(self, x, params=None, **kwargs):
            x = x.flatten(1)
            return F.linear(x, params["weight"][0], params["bias"][0])

    class Rule(nn.Module):
        def __init__(self):
            super().__init__()
            self.lr = nn.Parameter(torch.tensor(0.01))

        def update_params(
            self, names_weights_dict, names_grads_wrt_params_dict, **kwargs
        ):
            return {
                k: p - self.lr * names_grads_wrt_params_dict[k]
                for k, p in names_weights_dict.items()
            }

    def __init__(self, n, args):
        super().__init__()

        self.args = SimpleNamespace(alfa=False)
        self.classifier = self.Base(args.height * args.seq_len, n)
        self.meta_loss = nn.Linear(n, 1)
        self.meta_query_loss = nn.Linear(n, 1)
        self.meta_loss_adapter = nn.Linear(1, 1)
        self.meta_query_loss_adapter = nn.Linear(1, 1)
        self.inner_loop_optimizer = self.Rule()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, 2)

    def get_inner_loop_parameter_dict(self, params):
        return {k: v for k, v in params if v.requires_grad}

    def net_forward(
        self, x, y, weights, x_t, meta_loss_weights, meta_query_loss_weights, **kwargs
    ):
        s = self.classifier(x, params=weights)
        q = self.classifier(x_t, params=weights)

        def ml(z, p):
            return F.linear(z, p["weight"][0], p["bias"][0]).square().mean()

        l = (
            F.cross_entropy(s, y)
            + ml(s, meta_loss_weights)
            + ml(q, meta_query_loss_weights)
        )

        return l, s, l


def main():
    args = parser().parse_args()
    if args.packet_limit is None:
        args.packet_limit = max(256, args.seq_len)
    if args.reference_smoke_test:
        smoke_test(args, reference=True)
        return
    if args.smoke_test:
        smoke_test(args)
        return
    if args.test_inner_steps is None:
        args.test_inner_steps = args.inner_steps
    if args.test_inner_steps > args.inner_steps:
        raise ValueError("Test steps cannot exceed the number of learned inner steps")
    if (
        args.height != len(METAROCKETC_INPUT_FEATURE_NAMES)
        or not 16 <= args.seq_len <= 1024
        or args.num_features < 672
        or args.num_stages < 1
        or args.numba_threads < 1
    ):
        raise ValueError(
            "Require H=2 (signed packet size and packet IAT), 16 <= T <= 1024, num_features >= 672, stages and threads >= 1"
        )
    if args.first_order_steps < 0 or args.multi_step_loss_steps < 0:
        raise ValueError("Schedule steps cannot be negative")
    if (
        min(
            args.inner_steps,
            args.test_inner_steps,
            args.train_steps,
            args.eval_episodes,
            args.task_num,
            args.channels,
            args.iterations_per_epoch,
            args.log_every,
            args.q_query,
            args.height,
            args.seq_len,
        )
        < 1
        or args.warmup < 0
    ):
        raise ValueError("Positive sizes/steps and nonnegative warmup required")
    if not 1 <= args.simulation_views_per_flow <= 4:
        raise ValueError("--simulation-views-per-flow must be in [1, 4]")
    if args.tcp_aug and not any([args.nagle, args.shift, args.loss, args.duplication]):
        raise ValueError("--tcp-aug requires at least one simulator flag")
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("--train-fraction must be strictly between 0 and 1")
    if args.samples_per_label < 0:
        raise ValueError(
            "--samples-per-label must be nonnegative (0 means all eligible flows)"
        )
    if not args.data_pcap_dir:
        raise ValueError("--data-pcap-dir is required")
    if (
        args.packet_limit < args.seq_len
        or args.packet_limit > 1024
        or args.drop_seq_len < 1
        or args.drop_seq_len > args.seq_len
        or args.drop_seq_len > args.packet_limit
    ):
        raise ValueError("Invalid packet limit / sequence length configuration")

    args.output_dir = str(resolve_output_dir(args.output_dir, exact=args.output_dir_exact))
    start_experiment(
        args.output_dir,
        method="MetaRockETC",
        dataset=args.dataset,
        config=vars(args),
        model_input={
            "feature_names": list(METAROCKETC_INPUT_FEATURE_NAMES),
            "representation": "signed_packet_size_and_packet_inter_arrival_time_seconds",
            "layout": "NCHW",
            "channels": args.height,
            "sequence_length": args.seq_len,
            "packet_limit": args.packet_limit,
            "raw_feature_positions": {
                "direction": 0,
                "packet_length": 1,
                "relative_timestamp_microseconds": 2,
            },
        },
    )
    device = torch.device(args.device)
    if torch.cuda.device_count() > 1:
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to exactly one GPU; upstream uses visible device count"
        )
    if device.type == "cpu" and torch.cuda.is_available():
        raise ValueError("For CPU runs set CUDA_VISIBLE_DEVICES= before launching")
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

    tr = (
        sorted(c for c, x in data_train.items() if len(x))
        if train_labels is None
        else train_labels
    )
    te = (
        sorted(c for c, x in data_test.items() if len(x))
        if test_labels is None
        else test_labels
    )
    n = args.n_way if args.n_way is not None else min(5, len(tr), len(te))
    if not 2 <= n <= 8 or n > min(len(tr), len(te)):
        raise ValueError(
            f"Require 2 <= n_way <= min(train classes, test classes, 8); "
            f"got n_way={n}, train={len(tr)}, test={len(te)}"
        )
    if len(tr) != len(te) and args.n_way is None:
        print(
            "WARNING: using min(train classes,test classes); confirm this matches Ours."
        )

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
        "train counts:",
        {c: len(data_train[c]) for c in tr},
        "test counts:",
        {c: len(data_test[c]) for c in te},
        "base-flow split:",
        split_stats,
        "N-way:",
        n,
        flush=True,
    )
    seed_all(args.seed)  # cache hit/miss does not change model/sampling RNG
    rng = seed_rocket(args.seed, args.numba_threads)
    net = build_model(n, args, device)
    seed_all(args.seed)
    rng = seed_rocket(args.seed, args.numba_threads)
    counts = count_params(net)
    print("Parameter counts:", counts)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_config = dict(
        n_way=n,
        height=args.height,
        seq_len=args.seq_len,
        input_features=list(METAROCKETC_INPUT_FEATURE_NAMES),
        feature_view_version="metarocketc-native-raw-v2",
        channels=args.channels,
        num_features=args.num_features,
        num_stages=args.num_stages,
        inner_steps=args.inner_steps,
        alfa=args.alfa,
        outer_loss=args.outer_loss,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
        min_meta_lr=args.min_meta_lr,
        first_order_steps=args.first_order_steps,
        multi_step_loss_steps=args.multi_step_loss_steps,
        iterations_per_epoch=args.iterations_per_epoch,
    )
    data_config = dict(
        split_cache_key=split_cache_key,
        train_labels=tr,
        test_labels=te,
        shuffle_labels_seed=args.shuffle_labels_seed,
    )

    if args.eval_only_checkpoint:
        ckpt = torch.load(
            args.eval_only_checkpoint, map_location="cpu", weights_only=True
        )
        if ckpt["model_config"] != model_config:
            raise ValueError("Checkpoint configuration mismatch")
        if ckpt.get("data_config") != data_config:
            raise ValueError(
                "Checkpoint was trained with a different data split/label mapping"
            )
        if ckpt.get("split_cache_key") != split_cache_key:
            raise ValueError("Checkpoint was trained on a different Flow cache")
        if ckpt.get("selection_config") != selection_config:
            raise ValueError(
                "Checkpoint training/validation configuration mismatch; retrain"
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
        seconds, train_mem = train(net, train_ep, args, device, rng, selector=selector)
        selection = selector.metadata() if selector is not None else {}
        torch.save(
            dict(
                state_dict=net.state_dict(),
                model_config=model_config,
                data_config=data_config,
                split_cache_key=split_cache_key,
                selection_config=selection_config,
                selection=selection,
                train_labels=tr,
                test_labels=te,
                shuffle_labels_seed=args.shuffle_labels_seed,
                split_protocol="original_flow_train_test_and_episode_disjoint",
            ),
            out / "metarocketc.pt",
        )

    clean_train_accuracy = validation.diagnostic_evaluate(
        evaluate, net, clean_train_ep, args, device, args.eval_seed
    )
    result = evaluate(net, test_ep, args, device)
    result.update(
        clean_fit_accuracy_pct=clean_train_accuracy,
        clean_fit_minus_test_accuracy_pct=clean_train_accuracy - result["accuracy_pct"],
        validation_config=selection_config,
        validation=selection,
        fit_flow_counts={str(c): len(clean_groups[c]) for c in tr},
        fit_augmented_row_counts={
            str(c): len(fit_groups[c]) - len(clean_groups[c]) for c in tr
        },
        validation_flow_counts={str(c): len(val_groups[c]) for c in tr},
    )
    result.update(counts)
    result.update(
        method="MeTaRockETC",
        input_features=list(METAROCKETC_INPUT_FEATURE_NAMES),
        feature_view_version="metarocketc-native-raw-v2",
        feature_transform="signed_packet_length_and_first_difference_of_relative_timestamp_seconds",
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
        shuffle_labels_seed=args.shuffle_labels_seed,
        flow_split=split_stats,
        gpu_hours=seconds / 3600
        if seconds is not None and device.type == "cuda"
        else None,
        training_seconds=seconds,
        train_peak_memory_gb=train_mem,
        peak_memory_gb=train_mem,
        adaptation_protocol="transductive_unlabeled_query",
        query_latency_scope="final_joint_support_query_forward",
        rocket_fit_policy="fit_once_per_episode_on_joint_support_query",
        rocket_feature_dim=int(
            net.classifier.layer_dict["mlp0"].linear.weights.shape[1]
        ),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        cpu_count=os.cpu_count(),
        cpu_arch=platform.machine(),
        cpu_model=platform.processor(),
        torch_version=str(torch.__version__),
        config=vars(args),
    )
    result.update(
        numba_version=numba.__version__,
        numba_threads=numba.get_num_threads(),
        numpy_version=np.__version__,
    )
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    finish_experiment(out)

    fields = [
        "meta_model_params_m",
        "target_params_m",
        "gpu_hours",
        "adaptation_ms",
        "query_ms_per_episode",
        "peak_memory_gb",
    ]
    cells = ["N/A" if result[k] is None else f"{result[k]:.4f}" for k in fields]
    row = r"MeTaRockETC \cite{zhao2024metarocketc} & " + " & ".join(cells) + r" \\"
    (out / "efficiency_row.tex").write_text(row + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    print(row)


if __name__ == "__main__":
    """
    DATASETS="sc" \
    SHOTS="10" \
    AUGS="no_aug" \
    RESULT_ROOT="./results/debug_metarocketc" \
    bash run_metarocketc_all.sh \
        --num-features 672 \
        --channels 8 \
        --inner-steps 2 \
        --train-steps 2 \
        --task-num 1 \
        --eval-episodes 5 \
        --warmup 2 \
        --log-every 1
    """
    main()
