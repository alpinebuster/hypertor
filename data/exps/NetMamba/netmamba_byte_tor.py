"""NetMamba few-shot evaluation on HyperTor Flow IDs with the released checkpoint.

Raw captures: shared HyperTor flow partitioning, then upstream byte encoder.
Flow PCAPs: upstream read_5hp_list. PNGs: upstream 40x40 grayscale format.

HyperTor owns PCAP flow extraction, sampling and stratified train/test splitting.
NetMamba keeps its native 1600-byte packet-prefix representation and episode FT.
"""

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dataset.dataset_common import raw_packet_to_string, read_5hp_list
from src.models_net_mamba import net_mamba_classifier
from src.util.lr_decay import param_groups_lrd

from hypertor.core.episode_capacity import count_for_class
from hypertor.core.baseline_validation import select_adaptation_steps
from hypertor.core.episode_capacity import apply_adaptive_query
from hypertor.core.episode_capacity import required_test_flows
from hypertor.core import pcap_cache as pc
from hypertor.core.episode_capacity import rebalance_split_counts

CLASSES = (
    "Browsing",
    "Chat",
    "Email",
    "File Transfer",
    "P2P",
    "Audio",
    "Video",
    "VoIP",
)
ALIASES = {
    "browsing": 0,
    "chat": 1,
    "email": 2,
    "mail": 2,
    "filetransfer": 3,
    "ftp": 3,
    "sftp": 3,
    "p2p": 4,
    "torrent": 4,
    "audio": 5,
    "video": 6,
    "streaming": 6,
    "voip": 7,
}
OFFICIAL_SHA = "30537edbff2f7db69fe4c9bd157a5e50d932278beb7f70de7eb995a35fce35e3"
BYTE_PACKET_NUM = 5
HEADER_BYTES = 80
PAYLOAD_BYTES = 240
BYTES_PER_PACKET = HEADER_BYTES + PAYLOAD_BYTES
HEX_CHARS_PER_PACKET = BYTES_PER_PACKET * 2
BYTE_LEN = BYTE_PACKET_NUM * BYTES_PER_PACKET
BYTE_ENCODING = {
    "encoder": "NetMamba.dataset_common.raw_packet_to_string",
    "packets_per_flow": BYTE_PACKET_NUM,
    "header_bytes": HEADER_BYTES,
    "payload_bytes": PAYLOAD_BYTES,
    "hex_chars_per_packet": HEX_CHARS_PER_PACKET,
    "byte_length": BYTE_LEN,
    "remove_ip": True,
    "keep_payload": True,
    "ipv6_policy": "zero_packet_like_upstream",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def class_id(value):
    if str(value).isdigit() and 0 <= int(value) < 8:
        return int(value)
    key = re.sub(r"[^a-z0-9]", "", str(value).lower())
    if key not in ALIASES:
        raise ValueError(f"Invalid class: {value!r}")
    return ALIASES[key]


def infer_label(relative, overrides):
    if relative in overrides:
        v = overrides[relative]
        return None if v is None else class_id(v)

    path = Path(relative)
    stem = re.sub(r"[\s_-]+", "-", path.stem.strip().lower())
    m = re.match(
        r"^(?:tor-)?(file-transfer|browsing|email|audio|video|voip|chat|mail|ftp|p2p)(?=\d|-|$)",
        stem,
    )
    if m:
        return class_id(m.group(1))
    if re.match(r"^(?:tor-?)?spotify", stem):
        return 5
    if re.match(r"^(?:tor-?)?(?:vimeo|youtube)", stem):
        return 6
    if re.match(r"^torrent(?=\d|-|$)", stem):
        return 4

    for part in reversed(path.parts[:-1]):
        key = re.sub(r"[^a-z0-9]", "", part.lower())
        if key in ALIASES or (key.isdigit() and 0 <= int(key) < 8 and part.isdigit()):
            # Numeric class directory allowed for already labeled upstream flow/PNG layouts
            return class_id(part)

    raise ValueError(f"No reliable label for {relative!r}; supply --label-map JSON")


def parse_labels(text):
    if not text:
        return None

    labels = []
    for token in text.split(","):
        if "-" in token:
            a, b = map(int, token.split("-"))
            labels.extend(range(a, b + 1))
        else:
            labels.append(int(token))

    if (
        not labels
        or len(set(labels)) != len(labels)
        or any(i not in range(8) for i in labels)
    ):
        raise ValueError("Use unique global IDs in 0..7, e.g. 0-3,5-7")

    return labels


def setup_upstream(root):
    root = Path(root).expanduser().resolve()
    if not (root / "src" / "models_net_mamba.py").is_file():
        raise FileNotFoundError(f"Not a NetMamba repository: {root}")
    for path in (root, root / "src", root / "dataset"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return root


def packet_prefix_to_array(parts):
    """Pack the first five upstream 80-header + 240-payload byte records."""
    if not parts or len(parts) > BYTE_PACKET_NUM or any(
        len(part) != HEX_CHARS_PER_PACKET for part in parts
    ):
        raise ValueError("Invalid packet prefix")
    return np.frombuffer(
        bytes.fromhex("".join(parts).ljust(BYTE_LEN * 2, "0")), dtype=np.uint8
    ).copy()


def _native_packet_part(packet):
    """Use the upstream NetMamba IPv4 byte encoder without extra IPv6 semantics."""
    try:
        # Work on a copy because raw_packet_to_string anonymizes IP addresses in place.
        header, payload = raw_packet_to_string(
            packet.copy(), remove_ip=True, keep_payload=True
        )
        part = header + payload
        if len(part) != HEX_CHARS_PER_PACKET:
            raise ValueError("Unexpected upstream packet byte layout")
        return part
    except Exception:
        # Match upstream read_5hp_list: a packet that cannot be decoded as IPv4
        # contributes one all-zero 320-byte record.
        return "0" * HEX_CHARS_PER_PACKET


def capture_arrays(path, idle_timeout=30.0, min_packets=5, include_udp=False, active_timeout=120):
    """Standalone capture encoding uses the same per-PCAP cache and replay."""
    path = Path(path).resolve()
    options = pc.PcapOptions(idle_timeout=idle_timeout, active_timeout=active_timeout, include_udp=include_udp,
                             parser_backend="darkflow", packet_limit=max(5, min_packets))
    source = {"path": path.name, **pc._stat(path), "label": 0}
    with tempfile.TemporaryDirectory() as temp:
        ready, _ = pc._collect_raw_sources(path.parent, [source], Path(temp), options)
        for _, db in ready:
            with pc._read_db(db) as conn:
                ids = [row[0] for row in conn.execute("SELECT id FROM flows WHERE n >= ? ORDER BY id", (min_packets,))]
            def encode(flow, raw, prefix, lengths, times):
                return packet_prefix_to_array([_native_packet_part(pkt) for pkt in prefix])
            values = pc._replay_selected_flows(path, db, ids, encode)
            for fid in ids:
                yield values[fid]


def file_arrays(path, args):
    if args.input_kind == "capture":
        yield from capture_arrays(
            path,
            args.idle_timeout,
            args.min_flow_packets,
            args.include_udp,
            getattr(args, "active_timeout", 120),
        )
    elif args.input_kind == "flow":
        # The input must already contain one flow, split using the chosen protocol
        # Official converter pads short flows; `--min-packets` applies to capture mode only
        value = read_5hp_list(
            str(path), if_augment=False, remove_ip=True, keep_payload=True
        )[0]["data"]
        yield np.asarray(value, dtype=np.uint8)
    else:
        with Image.open(path) as image:
            if image.size != (40, 40):
                raise ValueError(f"Expected native 40x40 NetMamba PNG: {path}")
            yield np.asarray(image.convert("L"), dtype=np.uint8).reshape(-1).copy()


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


def _flow_reference_manifest(refs):
    return {
        str(label): [
            f"{Path(db).resolve()}:{int(identity)}" for db, identity, _ in rows
        ]
        for label, rows in sorted(refs.items())
    }


def _extract_selected_hypertor_bytes(path, database, wanted_ids, args, pc):
    """Use the raw DB's exact flow partitioning, then encode native bytes."""

    def encode(flow, raw, prefix, lengths, times):
        if flow.full_n < args.min_flow_packets or not prefix:
            raise RuntimeError(
                f"Selected flow {flow.identity} has insufficient packets"
            )
        return packet_prefix_to_array([_native_packet_part(pkt) for pkt in prefix])

    return pc._replay_selected_flows(path, database, wanted_ids, encode)


def _read_byte_split_cache(path, cache_key):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata.get("cache_key") != cache_key:
                raise ValueError("NetMamba byte split cache key mismatch")
            if metadata.get("cache_schema") != 6:
                raise ValueError("Unsupported NetMamba byte split cache schema")
            if metadata.get("pcap_backend") != "darkflow" or metadata.get("pcap_flow_mode") != pc.FLOW_MODE:
                raise ValueError("Invalid NetMamba PCAP backend/contract")
            pc.sequence_source_from_manifest(metadata["pcap_backend"], metadata["effective_capture_modes"])
            if metadata.get("input_features") != ["native_packet_bytes"]:
                raise ValueError("NetMamba cache does not contain the native byte input")
            if (
                metadata.get("byte_backend") != "scapy"
                or metadata.get("byte_source") != "scapy_frame_decoder"
            ):
                raise ValueError("NetMamba raw bytes must use the Scapy frame decoder")
            if metadata.get("byte_encoding") != BYTE_ENCODING:
                raise ValueError("NetMamba cache uses a different byte encoding")
            labels = [int(value) for value in metadata["labels"]]
            train_data = {
                label: stored[f"train_class_{label}"].copy() for label in labels
            }
            test_data = {
                label: stored[f"test_class_{label}"].copy() for label in labels
            }

        for split_name, data, count_key in (
            ("train", train_data, "train_flow_counts"),
            ("test", test_data, "test_flow_counts"),
        ):
            for label, array in data.items():
                if (
                    array.ndim != 2
                    or array.shape[1] != BYTE_LEN
                    or array.dtype != np.uint8
                    or len(array) == 0
                ):
                    raise ValueError(
                        f"Invalid {split_name} byte cache for class {label}: "
                        f"shape={array.shape}, dtype={array.dtype}"
                    )
                expected = int(metadata[count_key][str(label)])
                if len(array) != expected:
                    raise ValueError(
                        f"Class {label} {split_name} byte count {len(array)} "
                        f"!= split count {expected}"
                    )

        if set(train_data) != set(test_data):
            raise ValueError("Train/test byte cache class sets differ")
        return train_data, test_data, metadata
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        logging.warning("[NETMAMBA BYTE CACHE INVALID] %s: %s; rebuilding", path, exc)
        return None


def _save_byte_split_cache(path, train_data, test_data, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": np.asarray(
            json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False)
        )
    }
    payload.update(
        {f"train_class_{label}": array for label, array in train_data.items()}
    )
    payload.update({f"test_class_{label}": array for label, array in test_data.items()})
    fd, name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp.npz", dir=path.parent
    )
    os.close(fd)
    try:
        np.savez_compressed(name, **payload)
        with open(name, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def prepare_data(args, netmamba_root):
    """Build native-byte Train and Test caches from HyperTor's shared Flow IDs.

    HyperTor remains the authority for PCAP inventory, deduplication, raw-flow
    extraction, eligible-flow sampling and train/test splitting. Since its raw
    SQLite cache intentionally omits payload bytes, selected Train and Test
    flows are replayed from source PCAPs and checked against their HyperTor
    feature rows before their native NetMamba byte arrays are accepted.

    Few-shot episodes always draw Support from Train and Query from Test. The
    two pools are disjoint by HyperTor flow identity, not merely by array index.
    """
    root = Path(args.data_pcap_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"PCAP directory does not exist: {root}")
    if args.input_kind != "capture":
        raise ValueError(
            "The shared HyperTor flow-split protocol currently requires --input-kind capture"
        )

    label_map = (
        str(Path(args.label_map).expanduser().resolve()) if args.label_map else ""
    )
    options = pc.PcapOptions(
        recursive=args.recursive,
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        active_timeout=getattr(args, "active_timeout", 120),
        label_map=label_map,
        strict_labels=not args.skip_unknown_labels,
        deduplicate=args.deduplicate,
        fingerprint=args.fingerprint,
        sampling_seed=args.pcap_sampling_seed,
        include_udp=args.include_udp,
        parser_backend="darkflow",
    )
    raw_cache = Path(args.cache_dir).expanduser().resolve() / "pcap" / args.dataset
    logging.info("[NETMAMBA PREP] scanning PCAP inventory: %s", root)
    records = pc._inventory(root, options)
    logging.info(
        "[NETMAMBA PREP] inventory ready: %d labeled PCAP files", len(records)
    )
    raw_cache_version = pc.RAW_CACHE_VERSION

    # Reuse shared raw extraction and exact membership replay.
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
            args.min_flow_packets,
            options.sampling_seed,
        )
    logging.info(
        "[NETMAMBA PREP] flow selection ready: classes=%d flows=%d; "
        "building deterministic Train/Test split",
        len(selected),
        sum(len(rows) for rows in selected.values()),
    )

    if not selected:
        raise ValueError(f"No eligible labeled HyperTor flows in {root}")
    if pc._inventory(root, options) != records:
        raise RuntimeError(
            "PCAP inventory changed during HyperTor raw-cache extraction"
        )

    min_test_flows = required_test_flows(
        args.k_shot,
        args.q_query,
        adaptive_k=getattr(args, "adaptive_query", False),
    )
    train_selected, test_selected, split_stats = split_flow_references(
        selected, args.train_fraction, args.split_seed, min_test_flows
    )
    train_ids = {
        (str(database), int(identity))
        for refs in train_selected.values()
        for database, identity, _ in refs
    }
    test_ids = {
        (str(database), int(identity))
        for refs in test_selected.values()
        for database, identity, _ in refs
    }
    if train_ids & test_ids:
        raise RuntimeError("HyperTor train/test split contains overlapping flow IDs")

    manifest = {
        "train": _flow_reference_manifest(train_selected),
        "test": _flow_reference_manifest(test_selected),
    }
    manifest_sha256 = pc._digest(manifest)
    encoder_path = netmamba_root / "dataset" / "dataset_common.py"
    signature = {
        "schema": "netmamba-hypertor-byte-flow-split-v5-upstream-byte-parity",
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "skipped_pcaps": skipped_pcaps,
        "effective_capture_modes": [{"path": src["path"], "parser_backend": src["_effective_parser_backend"],
                                    "flow_mode": src["_effective_flow_mode"], "fallback_reason": src["_fallback_reason"]}
                                   for src, _ in raw_sources],
        "duplicates": duplicates,
        "raw_cache_version": raw_cache_version,
        "pcap_options": dataclasses.asdict(options),
        "selection": {
            "samples_per_label": args.samples_per_label,
            "minimum_packets": args.min_flow_packets,
            "sampling_seed": options.sampling_seed,
        },
        "split": {
            "train_fraction": args.train_fraction,
            "split_seed": args.split_seed,
            "minimum_test_flows": min_test_flows,
            "manifest_sha256": manifest_sha256,
        },
        "input_features": ["native_packet_bytes"],
        "byte_encoding": BYTE_ENCODING,
        "netmamba_encoder_sha256": sha256(encoder_path),
        "adapter_sha256": sha256(Path(__file__)),
    }
    cache_key = pc._digest(signature)
    split_cache = (
        Path(args.cache_dir).expanduser().resolve()
        / "netmamba_byte"
        / args.dataset
        / f"{cache_key}.npz"
    )
    pc.log_pcap_view_hash(cache_key, args.dataset, "netmamba_byte/train-test", split_cache)

    cached = (
        None if args.rebuild_cache else _read_byte_split_cache(split_cache, cache_key)
    )
    if cached is not None:
        logging.info("[NETMAMBA BYTE SPLIT CACHE HIT] %s", split_cache)
    if cached is None:
        with pc._build_lock(split_cache.with_suffix(".lock")):
            cached = (
                None
                if args.rebuild_cache
                else _read_byte_split_cache(split_cache, cache_key)
            )
            if cached is None:
                logging.info("[NETMAMBA BYTE SPLIT CACHE MISS] %s", split_cache)
                wanted_by_database = defaultdict(set)
                for split_refs in (train_selected, test_selected):
                    for refs in split_refs.values():
                        for database, identity, _ in refs:
                            wanted_by_database[Path(database)].add(int(identity))

                byte_by_database = {}
                source_by_database = {
                    Path(database): source for source, database in raw_sources
                }
                total_replay_files = len(wanted_by_database)
                for replay_index, (database, wanted) in enumerate(
                    sorted(wanted_by_database.items(), key=lambda item: str(item[0])),
                    start=1,
                ):
                    source = source_by_database.get(database)
                    if source is None:
                        raise RuntimeError(
                            f"No PCAP source record for raw DB {database}"
                        )
                    capture_path = root / source["path"]
                    logging.info(
                        "[NETMAMBA BYTE REPLAY] file=%d/%d path=%s selected_flows=%d",
                        replay_index,
                        total_replay_files,
                        source["path"],
                        len(wanted),
                    )
                    byte_by_database[database] = _extract_selected_hypertor_bytes(
                        capture_path, database, wanted, args, pc
                    )
                    logging.info(
                        "[NETMAMBA BYTE REPLAY DONE] file=%d/%d path=%s encoded_flows=%d",
                        replay_index,
                        total_replay_files,
                        source["path"],
                        len(byte_by_database[database]),
                    )

                def build_split(split_refs, split_name):
                    split_data = {}
                    for label, refs in sorted(split_refs.items()):
                        rows = [
                            byte_by_database[Path(database)][int(identity)]
                            for database, identity, _ in refs
                        ]
                        array = np.stack(rows).astype(np.uint8, copy=False)
                        if array.shape != (len(refs), BYTE_LEN):
                            raise RuntimeError(
                                f"Unexpected {split_name} class {label} byte cache "
                                f"shape: {array.shape}"
                            )
                        split_data[int(label)] = array
                    return split_data

                train_data = build_split(train_selected, "train")
                test_data = build_split(test_selected, "test")
                if set(train_data) != set(test_data):
                    raise RuntimeError("Train/test byte cache class sets differ")

                if pc._inventory(root, options) != records:
                    raise RuntimeError(
                        "PCAP inventory changed during NetMamba byte-cache construction"
                    )

                metadata = {
                    "cache_schema": 6,
                    "input_features": ["native_packet_bytes"],
                    "cache_key": cache_key,
                    "dataset": args.dataset,
                    "labels": sorted(train_data),
                    "split_protocol": "hypertor_flow_level_class_stratified",
                    "episode_protocol": "train_support_test_query_flow_disjoint",
                    "include_udp": bool(args.include_udp),
                    "pcap_flow_mode": options.flow_mode,
                    "pcap_backend": options.parser_backend,
                    "effective_capture_modes": signature["effective_capture_modes"],
                    "idle_timeout": args.idle_timeout,
                    "deduplicate": args.deduplicate,
                    "train_fraction": args.train_fraction,
                    "split_seed": args.split_seed,
                    "split_manifest_sha256": manifest_sha256,
                    "split_stats": split_stats,
                    "train_flow_counts": {
                        str(label): len(refs)
                        for label, refs in sorted(train_selected.items())
                    },
                    "test_flow_counts": {
                        str(label): len(refs)
                        for label, refs in sorted(test_selected.items())
                    },
                    "eligible_flow_counts": {
                        str(label): int(count)
                        for label, count in candidate_counts.items()
                    },
                    "selected_flow_counts": {
                        str(label): len(refs)
                        for label, refs in sorted(selected.items())
                    },
                    "duplicate_pcap_files": len(duplicates),
                    "byte_length": BYTE_LEN,
                    "byte_encoder": "NetMamba.dataset_common.raw_packet_to_string",
                    "byte_backend": "scapy",
                    "byte_source": "scapy_frame_decoder",
                    "packets_per_flow": BYTE_PACKET_NUM,
                    "byte_encoding": BYTE_ENCODING,
                }
                _save_byte_split_cache(split_cache, train_data, test_data, metadata)
                cached = (train_data, test_data, metadata)
                logging.info("[NETMAMBA BYTE SPLIT CACHE SAVE] %s", split_cache)

    train_data, test_data, metadata = cached
    split_info = {
        "split_protocol": metadata["split_protocol"],
        "byte_encoding": metadata["byte_encoding"],
        "episode_protocol": metadata["episode_protocol"],
        "include_udp": bool(metadata.get("include_udp", False)),
        "pcap_flow_mode": metadata["pcap_flow_mode"],
        "pcap_backend": metadata["pcap_backend"],
        "effective_capture_modes": metadata["effective_capture_modes"],
        "idle_timeout": metadata["idle_timeout"],
        "deduplicate": metadata["deduplicate"],
        "train_fraction": metadata["train_fraction"],
        "split_seed": metadata["split_seed"],
        "split_manifest_sha256": metadata["split_manifest_sha256"],
        "split_cache_key": cache_key,
        "split_cache_path": str(split_cache),
        "split_stats": metadata["split_stats"],
        "train_flow_counts": metadata["train_flow_counts"],
        "test_flow_counts": metadata["test_flow_counts"],
        "eligible_flow_counts": metadata["eligible_flow_counts"],
    }
    for split_name, split_data in (("Train", train_data), ("Test", test_data)):
        print(
            f"NetMamba {split_name} Cache counts:",
            {
                f"{label}:{CLASSES[label]}": len(array)
                for label, array in sorted(split_data.items())
            },
            flush=True,
        )
    print(
        "Flow split:",
        json.dumps(
            {
                "train_fraction": args.train_fraction,
                "split_seed": args.split_seed,
                "manifest_sha256": manifest_sha256,
                "per_class": metadata["split_stats"],
            },
            indent=2,
        ),
        flush=True,
    )
    return train_data, test_data, cache_key, split_info


def choose_classes(train_data, test_data, args):
    train_labels, test_labels = set(train_data), set(test_data)
    if train_labels != test_labels:
        raise ValueError(
            "Train/test global class sets differ: "
            f"train={sorted(train_labels)}, test={sorted(test_labels)}"
        )
    labels = parse_labels(args.labels) or sorted(train_labels)
    missing_train = sorted(set(labels) - train_labels)
    missing_test = sorted(set(labels) - test_labels)
    if missing_train or missing_test:
        raise ValueError(
            f"Missing classes: train={missing_train}, test={missing_test}; "
            f"present={sorted(train_labels)}"
        )

    n_way = args.n_way if args.n_way is not None else len(labels)
    if not 2 <= n_way <= min(8, len(labels)):
        raise ValueError(f"N-way={n_way} incompatible with available labels={labels}")

    if getattr(args, "adaptive_query", False):
        if args.legacy_train_support:
            raise ValueError(
                "Adaptive K/Q requires held-out Support/Query; remove --legacy-train-support"
            )

        apply_adaptive_query(
            args,
            {c: len(train_data[c]) for c in labels},
            {c: len(test_data[c]) for c in labels},
            # Validation episodes use the complete outer Train pool; there is
            # no second Fit/Validation split to reserve capacity for.
            val_fraction=0.0,
        )

    k_by_class = getattr(args, "k_shot_by_class", None) or args.k_shot
    q_by_class = getattr(args, "q_query_by_class", None) or args.q_query
    small_train = {
        k: len(train_data[k])
        for k in labels
        if len(train_data[k]) < count_for_class(k_by_class, k)
    }
    small_test = {
        k: len(test_data[k])
        for k in labels
        if len(test_data[k]) < count_for_class(q_by_class, k)
    }
    if small_train or small_test:
        raise ValueError(
            "Insufficient flow-disjoint episode pools after classwise planning: "
            f"train={small_train}, test={small_test}. "
            "Increase --samples-per-label or adjust --train-fraction."
        )

    return labels, n_way


def sample_episode(train_data, test_data, labels, n_way, k, q, rng):
    selected = rng.choice(labels, size=n_way, replace=False).tolist()
    sx, sy, qx, qy = [], [], [], []
    for local, global_id in enumerate(selected):
        k_class = count_for_class(k, global_id)
        q_class = count_for_class(q, global_id)
        train_pool = train_data[global_id]
        test_pool = test_data[global_id]
        if len(train_pool) < k_class or len(test_pool) < q_class:
            raise ValueError(
                f"Class {global_id} needs {k_class} Support and {q_class} Query "
                f"flows; got {len(train_pool)} Train and {len(test_pool)} Test"
            )
        if train_data is test_data:
            required = k_class + q_class
            if len(test_pool) < required:
                raise ValueError(
                    f"Class {global_id}: need {required} distinct Support/Query flows"
                )
            indices = rng.choice(len(test_pool), size=required, replace=False)
            si, qi = indices[:k_class], indices[k_class:]
        else:
            si = rng.choice(len(train_pool), size=k_class, replace=False)
            qi = rng.choice(len(test_pool), size=q_class, replace=False)

        sx.append(train_pool[si])
        sy.extend([local] * k_class)
        qx.append(test_pool[qi])
        qy.extend([local] * q_class)

    def shuffle(xs, ys):
        xs, ys = np.concatenate(xs), np.asarray(ys, dtype=np.int64)
        p = rng.permutation(len(ys))
        return xs[p], ys[p]

    xs, ys = shuffle(sx, sy)
    xq, yq = shuffle(qx, qy)
    return xs, ys, xq, yq, selected


def normalized(x, device):
    return (
        torch.from_numpy(x)
        .to(device=device, dtype=torch.float32)
        .reshape(-1, 1, 40, 40)
        .div_(255.0)
        .sub_(0.5)
        .div_(0.5)
    )


def load_official(args, n_way, device):
    path = Path(args.checkpoint)
    digest = sha256(path)
    if digest.lower() != args.checkpoint_sha256.lower():
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: {digest}. Expected {args.checkpoint_sha256}"
        )

    # The official checkpoint includes optimizer/argparse metadata; load only the
    # verified, trusted checkpoint supplied by the user
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    model = net_mamba_classifier(
        byte_length=BYTE_LEN, num_classes=n_way, drop_path_rate=args.drop_path
    )
    target = model.state_dict()
    source = {}
    for key, value in target.items():
        if key.startswith("head."):
            continue
        if key not in state or state[key].shape != value.shape:
            raise ValueError(
                f"Missing or incompatible pretrained tensor {key}: expected {tuple(value.shape)}"
            )
        source[key] = state[key]

    msg = model.load_state_dict(source, strict=False)
    if set(msg.missing_keys) != {"head.weight", "head.bias"} or msg.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint load report: {msg}")

    model = model.to(device)
    source = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if not key.startswith("head.")
    }
    print(
        f"Loaded {len(source)} encoder tensors, decoder ignored; SHA256={digest}",
        flush=True,
    )

    return model, source, digest


def make_optimizer(model, args, group_fn):
    groups = group_fn(
        model,
        args.weight_decay,
        no_weight_decay_list=model.no_weight_decay(),
        layer_decay=args.layer_decay,
    )
    for group in groups:
        # Upstream training scheduler normally applies lr_scale; here LR is constant
        group["lr"] = args.ft_lr * group["lr_scale"]
    return torch.optim.AdamW(groups, lr=args.ft_lr)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    return (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    )


def run_episode(model, source, episode, args, device, group_fn):
    xs, ys, xq, yq, selected = episode
    xs, xq = normalized(xs, device), normalized(xq, device)
    ys, yq = torch.from_numpy(ys).to(device), torch.from_numpy(yq).to(device)
    # Input transfer and normalization excluded consistently with other baseline timers
    model.zero_grad(set_to_none=True)
    sync(device)
    reset_peak(device)
    start = time.perf_counter()
    with torch.no_grad():
        model.load_state_dict(source, strict=False)
        nn.init.trunc_normal_(model.head.weight, std=2e-5)
        nn.init.zeros_(model.head.bias)

    model.train()
    optimizer = make_optimizer(model, args, group_fn)
    mb = args.ft_batch_size or len(ys)
    for _ in range(args.ft_steps):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(ys), device=device)
        # Each update uses every labeled support sample, accumulated in microbatches
        for ids in order.split(mb):
            loss = F.cross_entropy(
                model(xs[ids]),
                ys[ids],
                label_smoothing=args.label_smoothing,
                reduction="sum",
            ) / len(ys)
            loss.backward()
            del loss

        optimizer.step()

    model.zero_grad(set_to_none=True)
    del optimizer
    model.eval()

    sync(device)
    adapt_ms = (time.perf_counter() - start) * 1000
    adapt_peak = peak(device)
    reset_peak(device)
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        logits = torch.cat(
            [model(x) for x in xq.split(args.query_batch_size or len(xq))], dim=0
        )

    sync(device)
    query_ms = (time.perf_counter() - start) * 1000
    query_peak = peak(device)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite query logits; check LR/checkpoint/CUDA")
    predictions = logits.argmax(1)
    accuracy = (predictions == yq).float().mean().item() * 100

    # Store an episode-local confusion matrix. evaluate() maps it back to the
    # sparse global class IDs so the aggregate diagnostics remain interpretable.
    truth_np = yq.detach().cpu().numpy()
    prediction_np = predictions.detach().cpu().numpy()
    confusion = np.zeros((len(selected), len(selected)), dtype=np.int64)
    np.add.at(confusion, (truth_np, prediction_np), 1)

    with torch.no_grad():
        support_pred = torch.cat(
            [model(x) for x in xs.split(args.query_batch_size or len(xs))]
        ).argmax(1)
    support_acc = 100 * (support_pred == ys).float().mean().item()
    return (
        accuracy,
        adapt_ms,
        query_ms,
        adapt_peak,
        query_peak,
        selected,
        confusion,
        support_acc,
    )


def summary(
    records, args, model, source, digest, labels, n_way, fingerprint, device, split_info
):
    arr = np.asarray([r[:3] for r in records], dtype=float)

    # Aggregate query predictions in global label space (the dataset uses sparse
    # IDs such as 0,1,2,3,5,6,7 rather than a dense 0..N-1 mapping).
    label_to_index = {int(label): i for i, label in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for record in records:
        selected, local_confusion = record[5], np.asarray(record[6], dtype=np.int64)
        if local_confusion.shape != (len(selected), len(selected)):
            raise RuntimeError(
                f"Invalid episode confusion matrix: {local_confusion.shape}"
            )
        for local_true, global_true in enumerate(selected):
            for local_pred, global_pred in enumerate(selected):
                confusion[
                    label_to_index[int(global_true)], label_to_index[int(global_pred)]
                ] += local_confusion[local_true, local_pred]

    query_counts = confusion.sum(axis=1)
    per_class_accuracy = {
        str(label): (
            float(100.0 * confusion[i, i] / query_counts[i])
            if query_counts[i]
            else None
        )
        for i, label in enumerate(labels)
    }
    observed_class_accuracies = [
        value for value in per_class_accuracy.values() if value is not None
    ]

    def mem(i):
        return max(r[i] for r in records) if device.type == "cuda" else None

    adap_mem, q_mem = mem(3), mem(4)
    eval_mem = max(adap_mem, q_mem) if adap_mem is not None else None
    ft_gpu_h = float(arr[:, 1].sum() / 3.6e6) if device.type == "cuda" else None
    target = sum(p.numel() for p in model.parameters()) / 1e6
    encoder = (
        sum(
            p.numel()
            for key, p in model.named_parameters()
            if not key.startswith("head.")
        )
        / 1e6
    )
    result = dict(
        method="NetMamba",
        input_features=["native_packet_bytes"],
        input_representation="native_5_packet_prefix_bytes",
        dataset=args.dataset,
        n_way=n_way,
        k_shot=args.k_shot,
        q_query=args.q_query,
        requested_k_shot=(getattr(args, "episode_plan", None) or {}).get(
            "requested_k_shot", args.k_shot
        ),
        effective_k_shot=(
            min(args.k_shot_by_class.values())
            if getattr(args, "k_shot_by_class", None)
            else args.k_shot
        ),
        k_shot_by_class=(
            {str(k): int(v) for k, v in args.k_shot_by_class.items()}
            if getattr(args, "k_shot_by_class", None)
            else None
        ),
        requested_q_query=(getattr(args, "episode_plan", None) or {}).get(
            "requested_q_query", args.q_query
        ),
        effective_q_query=(
            min(args.q_query_by_class.values())
            if getattr(args, "q_query_by_class", None)
            else args.q_query
        ),
        q_query_by_class=(
            {str(k): int(v) for k, v in args.q_query_by_class.items()}
            if getattr(args, "q_query_by_class", None)
            else None
        ),
        episode_plan=getattr(args, "episode_plan", None),
        available_global_labels=labels,
        input_byte_length=BYTE_LEN,
        tcp_aug=None,
        train_tcp_aug=None,  # external official checkpoint; pretraining augmentation is unknown here
        test_tcp_aug=False,
        test_augmented_samples=0,
        test_support_augmented=False,
        test_query_augmented=False,
        augmentation_protocol="none_clean_support_clean_query_official_pretrained_checkpoint",
        adaptation_validation=split_info.get("adaptation_validation"),
        episode_protocol=split_info.get(
            "episode_protocol", "train_support_test_query_flow_disjoint"
        ),
        meta_model_params_m=None,
        target_params_m=target,
        encoder_params_m=encoder,
        head_params_m=target - encoder,
        offline_pretrain_gpu_hours=None,
        gpu_hours=ft_gpu_h if args.gpu_hours_scope == "adaptation" else None,
        gpu_hours_scope=args.gpu_hours_scope,
        adaptation_gpu_hours=ft_gpu_h,
        accuracy_pct=float(arr[:, 0].mean()),
        support_accuracy_pct=float(np.mean([r[7] for r in records]))
        if len(records[0]) > 7
        else None,
        support_minus_query_accuracy_pct=float(
            np.mean([r[7] for r in records]) - arr[:, 0].mean()
        )
        if len(records[0]) > 7
        else None,
        episode_accuracy_std_pct=float(arr[:, 0].std(ddof=1)) if len(arr) > 1 else None,
        per_class_query_accuracy_pct=per_class_accuracy,
        per_class_query_count={
            str(label): int(query_counts[i]) for i, label in enumerate(labels)
        },
        macro_per_class_query_accuracy_pct=(
            float(np.mean(observed_class_accuracies))
            if observed_class_accuracies
            else None
        ),
        query_confusion_matrix={
            "global_labels": [int(label) for label in labels],
            "class_names": {str(label): CLASSES[int(label)] for label in labels},
            "matrix": confusion.tolist(),
        },
        adaptation_ms=float(arr[:, 1].mean()),
        query_ms_per_episode=float(arr[:, 2].mean()),
        adaptation_p50_ms=float(np.percentile(arr[:, 1], 50)),
        adaptation_p95_ms=float(np.percentile(arr[:, 1], 95)),
        query_p50_ms=float(np.percentile(arr[:, 2], 50)),
        query_p95_ms=float(np.percentile(arr[:, 2], 95)),
        train_peak_memory_gb=None,
        adaptation_peak_memory_gb=adap_mem,
        query_peak_memory_gb=q_mem,
        eval_peak_memory_gb=eval_mem,
        peak_memory_scope=args.peak_scope,
        peak_memory_gb={
            "offline": None,
            "adaptation": adap_mem,
            "evaluation": eval_mem,
        }[args.peak_scope],
        eval_episodes=len(records),
        checkpoint_sha256=digest,
        data_fingerprint=fingerprint,
        split_protocol=split_info["split_protocol"],
        include_udp=split_info["include_udp"],
        pcap_flow_mode=split_info["pcap_flow_mode"],
        pcap_backend=split_info["pcap_backend"],
        idle_timeout=split_info["idle_timeout"],
        deduplicate=split_info["deduplicate"],
        train_fraction=split_info["train_fraction"],
        split_seed=split_info["split_seed"],
        split_manifest_sha256=split_info["split_manifest_sha256"],
        split_cache_key=split_info["split_cache_key"],
        split_cache_path=split_info["split_cache_path"],
        split_stats=split_info["split_stats"],
        train_flow_counts=split_info["train_flow_counts"],
        test_flow_counts=split_info["test_flow_counts"],
        eligible_flow_counts=split_info["eligible_flow_counts"],
        device=str(device),
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        config=vars(args),
    )
    return result


def save_result(result, records, args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    def f(v, d):
        return "N/A" if v is None else f"{v:.{d}f}"

    row = (
        r"NetMamba \cite{wang2024netmamba}"
        + " & "
        + " & ".join(
            f(result[k], d)
            for k, d in [
                ("meta_model_params_m", 4),
                ("target_params_m", 4),
                ("gpu_hours", 4),
                ("adaptation_ms", 3),
                ("query_ms_per_episode", 3),
                ("peak_memory_gb", 4),
            ]
        )
        + r" \\"
        + "\n"
    )
    (out / "efficiency_row.tex").write_text(row)
    (out / "accuracy_cells.tex").write_text(f(result["accuracy_pct"], 2) + " & N/A\n")
    np.savetxt(
        out / "episodes.csv",
        np.array(
            [
                [i + 1, *[np.nan if v is None else v for v in r[:5]]]
                for i, r in enumerate(records)
            ]
        ),
        delimiter=",",
        header="episode,accuracy_pct,adaptation_ms,query_ms,adapt_peak_gb,query_peak_gb",
        comments="",
    )


def evaluate(
    model,
    source,
    train_data,
    test_data,
    labels,
    n_way,
    args,
    device,
    group_fn,
    digest,
    fingerprint,
    split_info,
):
    if not getattr(args, "legacy_train_support", False):
        k_by_class = getattr(args, "k_shot_by_class", None) or args.k_shot
        q_by_class = getattr(args, "q_query_by_class", None) or args.q_query
        if any(
            len(test_data[c])
            < count_for_class(k_by_class, c) + count_for_class(q_by_class, c)
            for c in labels
        ):
            raise ValueError("Held-out Support/Query need classwise K+Q Test flows")
        split_info = dict(
            split_info, episode_protocol="heldout_support_query_flow_disjoint"
        )
        if args.val_episodes:
            if any(
                len(train_data[c])
                < count_for_class(k_by_class, c) + count_for_class(q_by_class, c)
                for c in labels
            ):
                raise ValueError(
                    "Insufficient outer Train flows for classwise adaptation validation"
                )
            import copy

            def score(steps):
                opts = copy.copy(args)
                opts.ft_steps = steps
                acc = []
                for i in range(args.val_episodes):
                    rng = np.random.default_rng(
                        np.random.SeedSequence([args.eval_seed, 371, i])
                    )
                    torch.manual_seed(args.seed + 371 + i)
                    ep = sample_episode(
                        train_data,
                        train_data,
                        labels,
                        n_way,
                        k_by_class,
                        q_by_class,
                        rng,
                    )
                    acc.append(
                        run_episode(model, source, ep, opts, device, group_fn)[0]
                    )
                return np.mean(acc)

            selection = select_adaptation_steps(args, score)
            args.ft_steps = selection["selected_ft_steps"]
            split_info["adaptation_validation"] = selection
        train_data = test_data
    records = []
    for i in range(-args.warmup, args.eval_episodes):
        # Independent per-episode seeds; warmup count cannot change measured episodes
        rng = np.random.default_rng(
            np.random.SeedSequence([args.eval_seed, int(i < 0), abs(i)])
        )
        torch.manual_seed(
            (
                args.seed
                + 1000003 * (i + args.warmup if i < 0 else i)
                + int(i < 0) * 99991
            )
            % (2**32)
        )
        episode = sample_episode(
            train_data,
            test_data,
            labels,
            n_way,
            getattr(args, "k_shot_by_class", None) or args.k_shot,
            getattr(args, "q_query_by_class", None) or args.q_query,
            rng,
        )
        row = run_episode(model, source, episode, args, device, group_fn)
        if i >= 0:
            records.append(row)
            if (i + 1) % args.log_every == 0 or i + 1 == args.eval_episodes:
                print(
                    f"Episode {i + 1}/{args.eval_episodes}: "
                    f"mean acc={np.mean([x[0] for x in records]):.2f}%, "
                    f"adapt={row[1]:.2f} ms, query={row[2]:.2f} ms",
                    flush=True,
                )

    result = summary(
        records,
        args,
        model,
        source,
        digest,
        labels,
        n_way,
        fingerprint,
        device,
        split_info,
    )
    save_result(result, records, args)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "config"}, indent=2
        ),
        flush=True,
    )


def reference_test(args):
    # Reference control-flow test, deliberately not a substitute for real Mamba
    torch.set_num_threads(1)
    rng = np.random.default_rng(10)
    train_data = {
        k: rng.integers(0, 128, size=(8, 1600), dtype=np.uint8)
        for k in (0, 1, 2, 3, 5, 6, 7)
    }
    test_data = {
        k: rng.integers(128, 256, size=(6, 1600), dtype=np.uint8)
        for k in (0, 1, 2, 3, 5, 6, 7)
    }

    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(1600, 8)
            self.head = nn.Linear(8, 7)

        def forward(self, x):
            return self.head(self.encoder(x.flatten(1)).relu())

        def no_weight_decay(self):
            return set()

    def groups(m, *a, **kw):
        return [{"params": list(m.parameters()), "lr_scale": 1.0}]

    m = Reference()
    source = {
        k: v.clone() for k, v in m.state_dict().items() if not k.startswith("head.")
    }
    args.k_shot = 2
    args.q_query = 3
    args.ft_steps = 2
    args.ft_batch_size = 4
    args.query_batch_size = 0

    labels, n = choose_classes(train_data, test_data, args)
    assert n == 7 and 4 not in labels
    ep = sample_episode(train_data, test_data, labels, n, 2, 3, rng)
    assert ep[0].shape == (14, 1600) and ep[2].shape == (21, 1600)
    assert set(ep[1]) == set(range(7)) and set(ep[3]) == set(range(7))
    assert int(ep[0].max()) < 128 and int(ep[2].min()) >= 128
    assert len(ep[4]) == 7
    assert normalized(
        np.array([[0, 255] * 800], dtype=np.uint8), torch.device("cpu")
    ).flatten()[:2].tolist() == [-1, 1]
    assert packet_prefix_to_array(["ab" * 320]).tolist() == [171] * 320 + [0] * 1280
    assert (
        infer_label("tor-email1.pcap", {}) == 2 and infer_label("P2P/abc.pcap", {}) == 4
    )

    torch.manual_seed(12)
    r1 = run_episode(m, source, ep, args, torch.device("cpu"), groups)
    assert any(not torch.equal(v, m.state_dict()[k]) for k, v in source.items())
    first = {k: v.clone() for k, v in m.state_dict().items()}
    torch.manual_seed(12)
    r2 = run_episode(m, source, ep, args, torch.device("cpu"), groups)
    assert r1[0] == r2[0] and all(
        torch.equal(v, m.state_dict()[k]) for k, v in first.items()
    )
    print(
        "CPU reference smoke test passed: 7-way sparse IDs, normalization, byte layout, fine-tuning and independent reset. Not a Mamba CUDA test."
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parent
    p.add_argument("--netmamba-root", default=str(default_root))
    p.add_argument(
        "--hypertor-root",
        default=os.environ.get("HYPERTOR_ROOT", "/workspace/hypertor"),
    )
    p.add_argument(
        "--dataset", choices=["cicdarknet", "tcub", "safesurf2025", "sc"], default="sc"
    )
    p.add_argument(
        "--data-pcap-dir",
        "--pcap-dir",
        dest="data_pcap_dir",
        help="Single HyperTor raw PCAP root for this dataset",
    )
    p.add_argument("--input-kind", choices=["capture"], default="capture")
    p.add_argument("--cache-dir", default="./cache")
    p.add_argument("--label-map", default="")
    p.add_argument("--skip-unknown-labels", action="store_true")
    p.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fingerprint", choices=["stat", "sha256"], default="stat")
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-udp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to UDP and ICMPv4/v6 flows; default is TCP-only",
    )
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument("--idle-timeout", type=float, default=30.0)
    p.add_argument("--active-timeout", type=int, default=120)
    p.add_argument(
        "--pcap-sampling-seed",
        "--data-seed",
        dest="pcap_sampling_seed",
        type=int,
        default=2026,
    )
    p.add_argument(
        "--min-flow-packets",
        "--min-packets",
        dest="min_flow_packets",
        type=int,
        default=5,
    )
    p.add_argument("--samples-per-label", type=int, default=0)
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--labels", default="")
    p.add_argument("--n-way", type=int)
    p.add_argument("--k-shot", type=int, default=10)
    p.add_argument(
        "--adaptive-query",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt K/Q independently per class to fit disjoint original-flow pools.",
    )
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument(
        "--disjoint",
        action="store_true",
        help=(
            "Deprecated compatibility flag; Support is now always sampled from "
            "Train and Query from the flow-disjoint Test split"
        ),
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Defaults to NETMAMBA_ROOT/checkpoints/pre-train.pth",
    )
    p.add_argument("--checkpoint-sha256", default=OFFICIAL_SHA)
    p.add_argument("--ft-steps", type=int, default=20)
    p.add_argument(
        "--capacity-val-fraction",
        type=float,
        default=0.0,
        help=(
            "Deprecated compatibility flag. Validation episodes use the full outer "
            "Train pool, so this must remain 0."
        ),
    )
    p.add_argument(
        "--val-episodes",
        type=int,
        default=16,
        help="Outer Train episodes for adaptation-step selection; 0 disables",
    )
    p.add_argument(
        "--legacy-train-support",
        action="store_true",
        help="Use historical Train Support/Test Query protocol without selection",
    )
    p.add_argument("--ft-lr", type=float, default=5e-4)
    p.add_argument(
        "--ft-batch-size",
        type=int,
        default=16,
        help="Support microbatch size; 0 means entire support set per forward",
    )
    p.add_argument(
        "--query-batch-size",
        type=int,
        default=0,
        help="0 means whole query episode in one forward",
    )
    p.add_argument("--layer-decay", type=float, default=0.75)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--gpu-hours-scope", choices=["offline", "adaptation"], default="offline"
    )
    p.add_argument(
        "--peak-scope",
        choices=["offline", "adaptation", "evaluation"],
        default="adaptation",
    )
    p.add_argument(
        "--output-dir", default="./results/netmamba/sc/10shot/no_aug/seed2026"
    )
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--cuda-smoke-test", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.smoke_test:
        reference_test(args)
        return

    if (
        min(
            args.k_shot,
            args.q_query,
            args.ft_steps,
            args.eval_episodes,
            args.log_every,
            args.min_flow_packets,
            args.packet_limit,
        )
        < 1
        or min(
            args.ft_batch_size,
            args.query_batch_size,
            args.samples_per_label,
            args.warmup,
            args.val_episodes,
            args.seed,
            args.eval_seed,
            args.pcap_sampling_seed,
            args.split_seed,
        )
        < 0
    ):
        raise ValueError("Invalid count or seed")
    if (
        args.packet_limit < 5
        or args.min_flow_packets > args.packet_limit
        or args.idle_timeout < 0
        or not 0.0 < args.train_fraction < 1.0
        or args.ft_lr <= 0
        or not 0 < args.layer_decay <= 1
        or not 0 <= args.label_smoothing <= 1
        or not 0 <= args.drop_path < 1
        or args.weight_decay < 0
    ):
        raise ValueError("Invalid preprocessing, split or optimizer configuration")
    if not 0 <= args.capacity_val_fraction < 1:
        raise ValueError("--capacity-val-fraction must be in [0, 1)")
    if args.val_episodes and args.capacity_val_fraction != 0:
        raise ValueError(
            "--capacity-val-fraction must be 0: validation episodes use the full outer Train pool"
        )

    netmamba_root = setup_upstream(args.netmamba_root)
    if not args.cuda_smoke_test:
        hypertor_root = Path(args.hypertor_root).expanduser().resolve()
        if not (hypertor_root / "hypertor" / "core" / "pcap_cache.py").is_file():
            raise FileNotFoundError(f"Not a HyperTor repository: {hypertor_root}")
        if str(hypertor_root) not in sys.path:
            sys.path.insert(0, str(hypertor_root))

    if args.checkpoint is None:
        args.checkpoint = str(netmamba_root / "checkpoints" / "pre-train.pth")

    if args.cuda_smoke_test:
        args.k_shot = 1
        args.q_query = 1
        args.ft_steps = 1
        args.eval_episodes = 1
        args.warmup = 0
        rng = np.random.default_rng(1)
        labels = list(range(7 if args.n_way == 7 else 8))
        n_way = len(labels)
        train_data = {
            key: rng.integers(0, 256, size=(3, BYTE_LEN), dtype=np.uint8)
            for key in labels
        }
        test_data = {
            key: rng.integers(0, 256, size=(3, BYTE_LEN), dtype=np.uint8)
            for key in labels
        }
        fingerprint = "synthetic_cuda_smoke"
        split_info = {}
    else:
        if not args.data_pcap_dir:
            raise ValueError("--data-pcap-dir is required")
        logging.basicConfig(level=logging.INFO)
        train_data, test_data, fingerprint, split_info = prepare_data(
            args, netmamba_root
        )
        if args.prepare_only:
            return
        labels, n_way = choose_classes(train_data, test_data, args)
        if args.disjoint:
            logging.warning(
                "--disjoint is deprecated and has no effect: Support/Query are "
                "always sampled from disjoint original Flow IDs"
            )

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Official NetMamba fused operators require CUDA; use `--smoke-test` "
            "for CPU reference testing"
        )

    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, source, digest = load_official(args, n_way, device)
    if args.cuda_smoke_test:
        episode = sample_episode(
            train_data, test_data, labels, n_way, 1, 1, np.random.default_rng(42)
        )
        print(
            "Official CUDA smoke:",
            run_episode(model, source, episode, args, device, param_groups_lrd),
            flush=True,
        )
        return

    print(
        f"{n_way}-way {args.k_shot}-shot; classes={labels}; "
        + (
            "Support=Train, Query=Test"
            if args.legacy_train_support
            else "Support=Test, Query=Test"
        )
        + " (flow-disjoint)",
        flush=True,
    )
    evaluate(
        model,
        source,
        train_data,
        test_data,
        labels,
        n_way,
        args,
        device,
        param_groups_lrd,
        digest,
        fingerprint,
        split_info,
    )


if __name__ == "__main__":
    """
    python netmamba_byte_tor.py \
        --dataset sc \
        --netmamba-root /workspace/NetMamba \
        --hypertor-root /workspace/hypertor \
        --data-pcap-dir /workspace/hypertor/data/_traces/_raw/SC/TOR \
        --cache-dir /data/cache/sc/cache \
        --train-fraction 0.8 --split-seed 2026 \
        --samples-per-label 0 --min-flow-packets 5 \
        --prepare-only
    """
    main()
