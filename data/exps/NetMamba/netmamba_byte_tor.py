"""NetMamba few-shot evaluation on HyperTor Flow IDs with the released checkpoint.

Raw captures: IPv4 TCP bidirectional flow grouping, then upstream byte encoder.
Flow PCAPs: upstream read_5hp_list. PNGs: upstream 40x40 grayscale format.

HyperTor owns PCAP flow extraction, sampling and stratified train/test splitting.
NetMamba keeps its native 1600-byte packet-prefix representation and episode FT.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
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
from collections import OrderedDict, defaultdict
from pathlib import Path
import binascii

from PIL import Image
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scapy.all import IP, IPv6, TCP, UDP, Raw, PcapReader
from scapy.layers.inet6 import IPv6ExtHdrFragment

from dataset.dataset_common import raw_packet_to_string, read_5hp_list
from src.models_net_mamba import net_mamba_classifier
from src.util.lr_decay import param_groups_lrd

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
BYTE_LEN = 1600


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
    """Each upstream encoded packet is 640 hex characters; fill to 3200."""
    if not parts or len(parts) > 5 or any(len(p) != 640 for p in parts):
        raise ValueError("Invalid packet prefix")
    return np.frombuffer(
        bytes.fromhex("".join(parts).ljust(3200, "0")), dtype=np.uint8
    ).copy()


def capture_arrays(path, idle_timeout, min_packets, include_udp=False):
    """Stream IPv4 TCP/optional UDP flows into NetMamba's native byte layout.

    The experiment path uses HyperTor Flow IDs below; this standalone helper
    follows the same transport-key/idle-timeout policy for direct capture use.
    """
    flows = {}

    def finish(record):
        if len(record["parts"]) >= min_packets:
            return packet_prefix_to_array(record["parts"])
        return None

    with PcapReader(str(path)) as reader:
        for packet in reader:
            tcp = packet.getlayer(TCP)
            udp = packet.getlayer(UDP) if include_udp else None
            if tcp is not None:
                transport, protocol = tcp, 6
                flags = int(tcp.flags)
                opening = bool(flags & 2) and not bool(flags & 16)
                syn_id = (
                    (str(packet[IP].src), int(tcp.seq))
                    if opening and IP in packet
                    else None
                )
            elif udp is not None:
                transport, protocol = udp, 17
                flags, syn_id = 0, None
            else:
                continue

            if IP not in packet or not isinstance(packet[IP].payload, (TCP, UDP)):
                continue

            src = (str(packet[IP].src), int(transport.sport))
            dst = (str(packet[IP].dst), int(transport.dport))
            key = (protocol, *tuple(sorted((src, dst))))
            now = float(packet.time)
            r = flows.get(key)
            if r is not None and (
                now - r["last"] > idle_timeout
                or (protocol == 6 and opening and r["syn"] != (src, int(tcp.seq)))
            ):
                out = finish(r)
                if out is not None:
                    yield out
                r = None
            if r is None:
                r = {
                    "last": now,
                    "syn": (src, int(tcp.seq)) if protocol == 6 and opening else None,
                    "parts": [],
                }
                flows[key] = r
            r["last"] = max(now, r["last"])
            if len(r["parts"]) < 5:
                # Upstream function modifies IP addresses in place; tuple was already captured
                try:
                    header, payload = raw_packet_to_string(
                        packet, remove_ip=True, keep_payload=True
                    )
                    part = header + payload
                    if len(part) != 640:
                        raise ValueError("Unexpected packet byte layout")
                except Exception:
                    part = "0" * 640  # same fallback as official read_5hp_list
                r["parts"].append(part)
            if protocol == 6 and flags & 4:
                out = finish(r)
                if out is not None:
                    yield out
                del flows[key]

    for r in flows.values():
        out = finish(r)
        if out is not None:
            yield out


def file_arrays(path, args):
    if args.input_kind == "capture":
        yield from capture_arrays(
            path, args.idle_timeout, args.min_packets, args.include_udp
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


def split_flow_references(selected, train_fraction, split_seed):
    """Use the exact per-class split protocol shared by the HyperTor baselines."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1")

    train_refs, test_refs, stats = {}, {}, {}
    for label, refs in sorted(selected.items()):
        if len(refs) < 2:
            raise ValueError(
                f"class {label} has only {len(refs)} eligible flows; "
                "at least two are required for a train/test split"
            )
        rng = np.random.default_rng(
            np.random.SeedSequence([int(split_seed), int(label)])
        )
        order = rng.permutation(len(refs))
        n_train = int(np.floor(len(refs) * train_fraction))
        n_train = min(max(n_train, 1), len(refs) - 1)
        train_idx = np.sort(order[:n_train])
        test_idx = np.sort(order[n_train:])

        train_part = [refs[int(i)] for i in train_idx]
        test_part = [refs[int(i)] for i in test_idx]
        train_ids = {(str(db), int(identity)) for db, identity, _ in train_part}
        test_ids = {(str(db), int(identity)) for db, identity, _ in test_part}
        if train_ids & test_ids:
            raise RuntimeError(f"class {label}: train/test flow overlap")

        train_refs[label] = train_part
        test_refs[label] = test_part
        stats[str(label)] = {
            "total_flows": int(len(refs)),
            "train_flows": int(len(train_part)),
            "test_flows": int(len(test_part)),
        }

    return train_refs, test_refs, stats


def _flow_reference_manifest(refs):
    return {
        str(label): [f"{Path(db).stem}:{int(identity)}" for db, identity, _ in rows]
        for label, rows in sorted(refs.items())
    }


def _extract_selected_hypertor_bytes(path, database, wanted_ids, args, pc):
    """Encode selected HyperTor flow IDs using NetMamba's official byte encoder.

    HyperTor's current SQLite cache stores packet metadata, not packet payloads.
    This second, streaming pass replays the same flow state machine and verifies
    every selected flow's full stored packet-feature prefix against its SQLite ID.
    A mismatch fails closed instead of silently assigning bytes to the wrong flow.
    """
    wanted_ids = {int(value) for value in wanted_ids}
    if not wanted_ids:
        return {}

    active = OrderedDict()
    encoded = {}
    selected_packet_counts = {}
    flow_count = 0
    watermark = 0
    idle_ns = (
        max(1, int(args.idle_timeout * 1_000_000_000)) if args.idle_timeout > 0 else 0
    )
    masks = (1, 2, 4, 8, 16, 32, 128, 64)

    def finish(flow):
        identity = flow["identity"]
        if identity not in wanted_ids:
            return
        if flow["full_n"] < args.min_flow_packets or not flow["parts"]:
            raise RuntimeError(
                f"Selected HyperTor flow {identity} in {path} has insufficient packets"
            )

        # Prove that this replayed flow ID is the exact flow stored by HyperTor
        expected = pc._load_sequence(database, identity)
        actual = np.asarray(flow["features"], dtype="<f8").T
        if actual.shape != expected.shape or not np.array_equal(expected, actual):
            raise RuntimeError(
                "NetMamba byte replay does not match HyperTor flow identity "
                f"{database.name}:{identity}; refusing to build a mismatched split cache"
            )

        encoded[identity] = packet_prefix_to_array(flow["parts"])
        selected_packet_counts[identity] = int(flow["full_n"])

    with PcapReader(str(path)) as packets:
        for packet in packets:
            time_ns = int(packet.time * 1_000_000_000)
            transport = packet.getlayer(TCP)
            protocol = 6 if transport is not None else 0
            if transport is None and args.include_udp:
                transport = packet.getlayer(UDP)
                if transport is not None:
                    protocol = 17
            if transport is None:
                continue

            if protocol == 6:
                flags = int(transport.flags)
                sequence = int(transport.seq)
                window = int(transport.window)
            else:
                # UDP has no TCP flags, sequence number, or receive window
                flags = sequence = window = 0

            ip = transport.underlayer
            while ip is not None and not isinstance(ip, (IP, IPv6)):
                ip = ip.underlayer
            if ip is None:
                continue

            ipv4 = isinstance(ip, IP)
            if ipv4 and (int(ip.frag) != 0 or (int(ip.flags) & 0x1)):
                continue
            if not ipv4 and IPv6ExtHdrFragment in ip:
                continue

            version = 4 if ipv4 else 6
            ip_flags = int(ip.flags) if ipv4 else 0
            src = (str(ip.src), int(transport.sport))
            dst = (str(ip.dst), int(transport.dport))
            endpoints = tuple(sorted((src, dst)))
            key = (version, protocol, *endpoints)

            watermark = max(watermark, time_ns)
            if idle_ns:
                cutoff = watermark - idle_ns
                while active and next(iter(active.values()))["last_ns"] <= cutoff:
                    _, expired = active.popitem(last=False)
                    finish(expired)

            flow = active.get(key)
            bare_syn = protocol == 6 and bool(flags & 0x02) and not bool(flags & 0x10)
            new_syn = (
                flow is not None
                and bare_syn
                and (flow["syn_sequence"] != sequence or src != flow["origin"])
            )
            if new_syn:
                finish(flow)
                del active[key]
                flow = None

            if flow is None:
                flow = {
                    "identity": flow_count,
                    "origin": src,
                    "first_ns": time_ns,
                    "last_ns": watermark,
                    "syn_sequence": sequence if bare_syn else None,
                    "full_n": 0,
                    "features": [],
                    "parts": [],
                }
                flow_count += 1
                active[key] = flow

            flow["last_ns"] = watermark
            flow["full_n"] += 1
            active.move_to_end(key)

            if flow["identity"] in wanted_ids and (
                len(flow["features"]) < args.packet_limit or len(flow["parts"]) < 5
            ):
                # Compute HyperTor's feature row before NetMamba's encoder
                # anonymizes the packet's IPv4 addresses in-place
                if len(flow["features"]) < args.packet_limit:
                    row = [
                        1 if src == flow["origin"] else -1,
                        len(ip),
                        max(0, time_ns - flow["first_ns"]) / 1000.0,
                        window,
                        *(int(bool(flags & mask)) for mask in masks),
                        int(ip.ttl if ipv4 else ip.hlim),
                        int(bool(ip_flags & 0x2)),
                        int(bool(ip_flags & 0x1)),
                    ]
                    flow["features"].append(row)

                if len(flow["parts"]) < 5:
                    try:
                        if ipv4:
                            header, payload = raw_packet_to_string(
                                packet, remove_ip=True, keep_payload=True
                            )
                        else:
                            # Upstream helper indexes IPv4 only; preserve its 80-byte
                            # header + 240-byte Raw-payload layout for IPv6 as well
                            ip.src = ip.dst = "::"
                            raw_layer = packet.getlayer(Raw)
                            payload_bytes = (
                                bytes(raw_layer) if raw_layer is not None else b""
                            )
                            header_bytes = bytes(ip)
                            if payload_bytes:
                                payload_hex = binascii.hexlify(payload_bytes).decode()
                                header_hex = binascii.hexlify(header_bytes).decode()
                                header_hex = header_hex.replace(payload_hex, "", 1)
                            else:
                                payload_hex = ""
                                header_hex = binascii.hexlify(header_bytes).decode()
                            header = header_hex[:160].ljust(160, "0")
                            payload = payload_hex[:480].ljust(480, "0")

                        part = header + payload
                        if len(part) != 640:
                            raise ValueError("Unexpected NetMamba packet byte layout")
                    except Exception:
                        # Match NetMamba's official read_5hp_list fallback
                        part = "0" * 640
                    flow["parts"].append(part)

            if protocol == 6 and flags & (0x01 | 0x04):
                finish(flow)
                del active[key]

    for flow in active.values():
        finish(flow)

    with pc._read_db(database) as connection:
        database_flow_count = int(
            connection.execute("SELECT COUNT(*) FROM flows").fetchone()[0]
        )
    if flow_count != database_flow_count:
        raise RuntimeError(
            f"Flow inventory mismatch for {path}: replay={flow_count}, "
            f"HyperTor SQLite={database_flow_count}"
        )

    with pc._read_db(database) as connection:
        expected_packet_counts = {}
        wanted_sorted = sorted(wanted_ids)
        for start in range(0, len(wanted_sorted), 500):
            batch = wanted_sorted[start : start + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = connection.execute(
                f"SELECT id, packet_count FROM flow_stats WHERE id IN ({placeholders})",
                batch,
            ).fetchall()
            expected_packet_counts.update(
                {int(identity): int(packet_count) for identity, packet_count in rows}
            )
    missing = wanted_ids - set(encoded)
    if missing:
        preview = sorted(missing)[:10]
        raise RuntimeError(
            f"Could not reconstruct selected HyperTor flow IDs in {path}: {preview}"
        )
    if selected_packet_counts != expected_packet_counts:
        raise RuntimeError(
            f"Full packet-count mismatch while replaying HyperTor flows from {path}"
        )
    return encoded


def _read_byte_split_cache(path, cache_key):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata.get("cache_key") != cache_key:
                raise ValueError("NetMamba byte split cache key mismatch")
            labels = [int(value) for value in metadata["labels"]]
            data = {label: stored[f"class_{label}"].copy() for label in labels}
        for label, array in data.items():
            if (
                array.ndim != 2
                or array.shape[1] != BYTE_LEN
                or array.dtype != np.uint8
                or len(array) == 0
            ):
                raise ValueError(
                    f"Invalid byte cache for class {label}: "
                    f"shape={array.shape}, dtype={array.dtype}"
                )
            expected = int(metadata["test_flow_counts"][str(label)])
            if len(array) != expected:
                raise ValueError(
                    f"Class {label} byte count {len(array)} != split count {expected}"
                )
        return data, metadata
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        logging.warning("[NETMAMBA BYTE CACHE INVALID] %s: %s; rebuilding", path, exc)
        return None


def _save_byte_split_cache(path, data, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": np.asarray(
            json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False)
        )
    }
    payload.update({f"class_{label}": array for label, array in data.items()})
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
    """Build NetMamba's native-byte Test Cache from HyperTor's shared Flow IDs.

    HyperTor remains the authority for PCAP inventory, deduplication, raw-flow
    extraction, eligible-flow sampling and train/test splitting. Since its raw
    SQLite cache intentionally omits payload bytes, selected Test flows are
    replayed from the source PCAPs and checked against their HyperTor feature
    rows before their native NetMamba byte arrays are accepted.
    """
    from hypertor.core import pcap_cache as pc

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
        label_map=label_map,
        strict_labels=not args.skip_unknown_labels,
        deduplicate=not args.no_deduplicate,
        fingerprint=args.fingerprint,
        sampling_seed=args.pcap_sampling_seed,
        include_udp=args.include_udp,
    )
    raw_cache = Path(args.cache_dir).expanduser().resolve() / "pcap" / args.dataset
    records = pc._inventory(root, options)
    try:
        scapy_version = importlib.metadata.version("scapy")
    except importlib.metadata.PackageNotFoundError:
        scapy_version = "not-installed"
    raw_implementation = pc._digest([pc._file_sha256(Path(pc.__file__)), scapy_version])

    # Same raw SQLite namespace, inventory, deduplication and build lock as
    # HyperTor, LEXNet, MAML, MeTaRockETC and ProtoNet
    with pc._build_lock(raw_cache / ".build.lock"):
        unique, duplicates = pc._deduplicate(
            root, records, raw_cache, options.deduplicate
        )
        raw_sources = [
            (
                source,
                pc._raw_cache(root, source, raw_cache, options, raw_implementation),
            )
            for source in unique
        ]
        selected, candidate_counts = pc._select_flows(
            raw_sources,
            args.samples_per_label,
            args.min_flow_packets,
            options.sampling_seed,
        )

    if not selected:
        raise ValueError(f"No eligible labeled HyperTor flows in {root}")
    if pc._inventory(root, options) != records:
        raise RuntimeError(
            "PCAP inventory changed during HyperTor raw-cache extraction"
        )

    train_selected, test_selected, split_stats = split_flow_references(
        selected, args.train_fraction, args.split_seed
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
        "schema": "netmamba-hypertor-byte-flow-split",
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "duplicates": duplicates,
        "raw_implementation": raw_implementation,
        "scapy_version": scapy_version,
        "pcap_options": dataclasses.asdict(options),
        "selection": {
            "samples_per_label": args.samples_per_label,
            "minimum_packets": args.min_flow_packets,
            "sampling_seed": options.sampling_seed,
        },
        "split": {
            "train_fraction": args.train_fraction,
            "split_seed": args.split_seed,
            "manifest_sha256": manifest_sha256,
        },
        "byte_encoding": {
            "encoder": "NetMamba.dataset_common.raw_packet_to_string",
            "packets_per_flow": 5,
            "hex_chars_per_packet": 640,
            "byte_length": BYTE_LEN,
            "remove_ip": True,
            "keep_payload": True,
        },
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

    cached = (
        None if args.rebuild_cache else _read_byte_split_cache(split_cache, cache_key)
    )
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
                for refs in test_selected.values():
                    for database, identity, _ in refs:
                        wanted_by_database[Path(database)].add(int(identity))

                byte_by_database = {}
                source_by_database = {
                    Path(database): source for source, database in raw_sources
                }
                for database, wanted in wanted_by_database.items():
                    source = source_by_database.get(database)
                    if source is None:
                        raise RuntimeError(
                            f"No PCAP source record for raw DB {database}"
                        )
                    capture_path = root / source["path"]
                    byte_by_database[database] = _extract_selected_hypertor_bytes(
                        capture_path, database, wanted, args, pc
                    )

                data = {}
                for label, refs in sorted(test_selected.items()):
                    rows = [
                        byte_by_database[Path(database)][int(identity)]
                        for database, identity, _ in refs
                    ]
                    data[int(label)] = np.stack(rows).astype(np.uint8, copy=False)

                for label, array in data.items():
                    if array.shape != (len(test_selected[label]), BYTE_LEN):
                        raise RuntimeError(
                            f"Unexpected class {label} byte cache shape: {array.shape}"
                        )

                if pc._inventory(root, options) != records:
                    raise RuntimeError(
                        "PCAP inventory changed during NetMamba byte-cache construction"
                    )

                metadata = {
                    "cache_key": cache_key,
                    "dataset": args.dataset,
                    "labels": sorted(data),
                    "split_protocol": "hypertor_flow_level_class_stratified",
                    "include_udp": bool(args.include_udp),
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
                    "packets_per_flow": 5,
                }
                _save_byte_split_cache(split_cache, data, metadata)
                cached = (data, metadata)
                logging.info("[NETMAMBA BYTE SPLIT CACHE SAVE] %s", split_cache)

    data, metadata = cached
    split_info = {
        "split_protocol": metadata["split_protocol"],
        "include_udp": bool(metadata.get("include_udp", False)),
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
    print(
        "NetMamba Test Cache counts:",
        {
            f"{label}:{CLASSES[label]}": len(array)
            for label, array in sorted(data.items())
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
    return data, cache_key, split_info


def choose_classes(data, args):
    labels = parse_labels(args.labels) or sorted(data)
    missing = sorted(set(labels) - set(data))
    if missing:
        raise ValueError(f"Missing global classes {missing}; present={sorted(data)}")

    n_way = args.n_way if args.n_way is not None else len(labels)
    if not 2 <= n_way <= min(8, len(labels)):
        raise ValueError(f"N-way={n_way} incompatible with available labels={labels}")

    required = (
        args.k_shot + args.q_query if args.disjoint else max(args.k_shot, args.q_query)
    )
    small = {k: len(data[k]) for k in labels if len(data[k]) < required}
    if small:
        raise ValueError(
            f"Need {required} flows/class, insufficient: {small}; do not silently drop classes"
        )

    return labels, n_way


def sample_episode(data, labels, n_way, k, q, rng, disjoint=False):
    selected = rng.choice(labels, size=n_way, replace=False).tolist()
    sx, sy, qx, qy = [], [], [], []
    for local, global_id in enumerate(selected):
        pool = data[global_id]
        if disjoint:
            ids = rng.choice(len(pool), size=k + q, replace=False)
            si, qi = ids[:k], ids[k:]
        else:
            si = rng.choice(len(pool), size=k, replace=False)
            qi = rng.choice(len(pool), size=q, replace=False)

        sx.append(pool[si])
        sy.extend([local] * k)
        qx.append(pool[qi])
        qy.extend([local] * q)

    def shuffle(xs, ys):
        xs, ys = np.concatenate(xs), np.asarray(ys, dtype=np.int64)
        p = rng.permutation(len(ys))
        return xs[p], ys[p]

    xs, ys = shuffle(sx, sy)
    xq, yq = shuffle(qx, qy)
    return xs, ys, xq, yq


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
    xs, ys, xq, yq = episode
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
    accuracy = (logits.argmax(1) == yq).float().mean().item() * 100

    return accuracy, adapt_ms, query_ms, adapt_peak, query_peak


def summary(
    records, args, model, source, digest, labels, n_way, fingerprint, device, split_info
):
    arr = np.asarray([r[:3] for r in records], dtype=float)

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
        dataset=args.dataset,
        n_way=n_way,
        k_shot=args.k_shot,
        q_query=args.q_query,
        available_global_labels=labels,
        input_byte_length=BYTE_LEN,
        tcp_aug=None,
        train_tcp_aug=None,  # external official checkpoint; pretraining augmentation is unknown here
        test_tcp_aug=False,
        test_augmented_samples=0,
        test_support_augmented=False,
        test_query_augmented=False,
        augmentation_protocol="none_clean_support_clean_query_official_pretrained_checkpoint",
        meta_model_params_m=None,
        target_params_m=target,
        encoder_params_m=encoder,
        head_params_m=target - encoder,
        offline_pretrain_gpu_hours=None,
        gpu_hours=ft_gpu_h if args.gpu_hours_scope == "adaptation" else None,
        gpu_hours_scope=args.gpu_hours_scope,
        adaptation_gpu_hours=ft_gpu_h,
        accuracy_pct=float(arr[:, 0].mean()),
        episode_accuracy_std_pct=float(arr[:, 0].std(ddof=1)) if len(arr) > 1 else None,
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
                [i + 1, *[np.nan if v is None else v for v in r]]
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
    data,
    labels,
    n_way,
    args,
    device,
    group_fn,
    digest,
    fingerprint,
    split_info,
):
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
            data, labels, n_way, args.k_shot, args.q_query, rng, args.disjoint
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
    data = {
        k: rng.integers(0, 256, size=(12, 1600), dtype=np.uint8)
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

    labels, n = choose_classes(data, args)
    assert n == 7 and 4 not in labels
    ep = sample_episode(data, labels, n, 2, 3, rng, True)
    assert ep[0].shape == (14, 1600) and ep[2].shape == (21, 1600)
    assert set(ep[1]) == set(range(7)) and set(ep[3]) == set(range(7))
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
    p.add_argument("--no-deduplicate", action="store_true")
    p.add_argument("--fingerprint", choices=["stat", "sha256"], default="stat")
    p.add_argument("--recursive", action="store_true")
    p.add_argument(
        "--include-udp",
        action="store_true",
        help="Include UDP 5-tuple flows from HyperTor",
    )
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument("--idle-timeout", type=float, default=120.0)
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
        default=3,
    )
    p.add_argument("--samples-per-label", type=int, default=100)
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--labels", default="")
    p.add_argument("--n-way", type=int)
    p.add_argument("--k-shot", type=int, default=10)
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument(
        "--disjoint",
        action="store_true",
        help="Use distinct support/query flow indices within each Test episode",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Defaults to NETMAMBA_ROOT/checkpoints/pre-train.pth",
    )
    p.add_argument("--checkpoint-sha256", default=OFFICIAL_SHA)
    p.add_argument("--ft-steps", type=int, default=20)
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
        data = {
            key: rng.integers(0, 256, size=(3, BYTE_LEN), dtype=np.uint8)
            for key in labels
        }
        fingerprint = "synthetic_cuda_smoke"
        split_info = {}
    else:
        if not args.data_pcap_dir:
            raise ValueError("--data-pcap-dir is required")
        logging.basicConfig(level=logging.INFO)
        data, fingerprint, split_info = prepare_data(args, netmamba_root)
        if args.prepare_only:
            return
        labels, n_way = choose_classes(data, args)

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
            data, labels, n_way, 1, 1, np.random.default_rng(42), True
        )
        print(
            "Official CUDA smoke:",
            run_episode(model, source, episode, args, device, param_groups_lrd),
            flush=True,
        )
        return

    print(
        f"{n_way}-way {args.k_shot}-shot; classes={labels}; "
        f"Support/Query disjoint={args.disjoint}",
        flush=True,
    )
    evaluate(
        model,
        source,
        data,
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
        --samples-per-label 100 --min-flow-packets 3 \
        --prepare-only
    """
    main()
