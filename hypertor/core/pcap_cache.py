"""PCAP -> raw IP-flow cache -> configuration-specific `NumPy` cache.

Training output: {global_label: normalized float32[N, 1, H, T]}.
SQLite stores raw features; normalization is applied only to NPZ views.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
from datetime import datetime, timezone
from statistics import mean, median
import hashlib
import importlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import struct
import tempfile
import time
from collections import defaultdict
from typing import Any, Iterator
import zipfile

import numpy as np

from hypertor.sequence_time import chronological_sequence, packet_iat_us

LOG = logging.getLogger(__name__)
SCHEMA = "hypertor-pcap"
# Cache keys are based on source inventory and effective preprocessing settings,
# not hashes of this module, the simulator source, or installed package versions.
# Bump these versions manually only when the corresponding cached data semantics
# change (raw packet parsing/flow extraction or final feature construction).
RAW_CACHE_VERSION = 19
VIEW_CACHE_VERSION = 22  # Signed length/elapsed-time/IAT model view.
# Single flow contract: native DarkFlow bidirectional IP-flow lifecycle.
DARKFLOW_IDLE_TIMEOUT = 30.0
FLOW_MODE = "darkflow"
DARKFLOW_FLOW_API_VERSION = 3
DARKFLOW_ACTIVE_TIMEOUT = 120
DARKFLOW_EXPIRATION_CHECK_INTERVAL = 5
TIMESTAMP_DAY_NS = 86_400_000_000_000
TIMESTAMP_OUTLIER_DAYS = 180
TIMESTAMP_REFERENCE_PACKETS = 4096
PARSER_BACKENDS = ("darkflow", "scapy")
FALLBACK_BACKENDS = ("none", "scapy")
DARKFLOW_API_VERSION = 2
UNLABELED_ID = -1
CLASS_NAMES = (
    "Browsing",
    "Chat",
    "Email",
    "File Transfer",
    "P2P",
    "Audio",
    "Video",
    "VoIP",
)
# Full raw PCAP extraction schema; HyperTor projects its model view to three fields.
# Do not shrink this tuple: LEXNet, MAML/ProtoNet/MeTaRockETC, and the native-byte
# adapters use their own feature representations from the same raw-flow records.
FEATURE_NAMES = (
    "pkt_dir_seq",
    "pkt_len_seq",
    "pkt_usec_seq",
    "tcp_window_seq",
    "fin_seq",
    "syn_seq",
    "rst_seq",
    "psh_seq",
    "ack_seq",
    "urg_seq",
    "cwr_seq",
    "ece_seq",
    "ttl_seq",
    "ip_df_seq",
    "ip_mf_seq",
)
LEN_FEATURES = len(FEATURE_NAMES)
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}

# HyperTor, MAML and ProtoNet consume three transformed packet-sequence
# channels. These are model-view names, not names in the 15-field raw schema.
HYPERTOR_FEATURE_NAMES = (
    "signed_log_packet_length",
    "signed_log_relative_time",
    "signed_log_iat",
)
HYPERTOR_FEATURE_INDICES = (0, 1, 2)


def select_feature_axis(array, feature_names, *, axis):
    """Select named rows from the full raw-flow feature schema along ``axis``."""
    values = np.asarray(array)
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be a non-empty sequence of unique names")
    unknown = [name for name in names if name not in FEATURE_INDEX]
    if unknown:
        raise ValueError(f"Unknown raw-flow feature names: {unknown}")
    axis = int(axis)
    if axis < 0:
        axis += values.ndim
    if axis < 0 or axis >= values.ndim:
        raise ValueError(f"Invalid feature axis {axis} for shape {values.shape}")
    if values.shape[axis] != LEN_FEATURES:
        raise ValueError(
            f"Expected {LEN_FEATURES} raw feature rows on axis {axis}, "
            f"got shape {values.shape}"
        )
    indices = tuple(FEATURE_INDEX[name] for name in names)
    return np.take(values, indices, axis=axis)


def select_hypertor_feature_axis(array, *, axis):
    """Select the three transformed HyperTor channels from a normalized view.

    Unlike :func:`select_feature_axis`, this selects model channels, not raw
    extraction fields. The first three rows are overwritten by
    ``_normalize_features`` with signed log-length, signed log-elapsed-time,
    and signed log-IAT respectively.
    """
    values = np.asarray(array)
    axis = int(axis)
    if axis < 0:
        axis += values.ndim
    if axis < 0 or axis >= values.ndim:
        raise ValueError(f"Invalid feature axis {axis} for shape {values.shape}")
    if values.shape[axis] != LEN_FEATURES:
        raise ValueError(
            f"Expected {LEN_FEATURES} normalized feature rows on axis {axis}, "
            f"got shape {values.shape}"
        )
    return np.take(values, HYPERTOR_FEATURE_INDICES, axis=axis)


NORMALIZATION = {
    "version": "signed-log-length-elapsed-iat-v5",
    # Reference scales, not clipping limits or dataset-fitted statistics.
    # log1p keeps values beyond these references finite and compresses OOD
    # tails instead of collapsing all large values to the same clipped value.
    "packet_length_reference_bytes": 1500.0,
    "relative_time_reference_us": 120_000_000.0,
    "iat_reference_us": 1_000_000.0,
    "time_representation": "signed_log_relative_elapsed_and_per_packet_iat_us",
    "fit_scope": "fixed_physical_scales_no_train_or_test_statistics",
    "tcp_window_bytes": 65535.0,
    "ttl": 255.0,
}
_ALIASES = {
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
_DATASETS = {
    "cic": "cicdarknet",
    "cicdarknet": "cicdarknet",
    "safesurf": "safesurf2025",
    "ss": "safesurf2025",
    "safesurf2025": "safesurf2025",
    "tcub": "tcub",
    "sc": "sc",
    "self-built": "sc",
}


@dataclasses.dataclass(frozen=True)
class PcapOptions:
    recursive: bool = False
    packet_limit: int = 256
    idle_timeout: float = DARKFLOW_IDLE_TIMEOUT
    active_timeout: int = DARKFLOW_ACTIVE_TIMEOUT
    label_map: str = ""
    strict_labels: bool = True
    deduplicate: bool = True
    fingerprint: str = "stat"  # "sha256" re-reads source bytes on every invocation
    sampling_seed: int = 2026
    unlabeled: bool = False
    include_udp: bool = True
    flow_mode: str = dataclasses.field(default=FLOW_MODE, init=False)
    parser_backend: str = "darkflow"
    # DarkFlow remains primary. Scapy is used only for recognized DarkFlow
    # capture-format failures, never as a silent default.
    fallback_backend: str = "scapy"


@dataclasses.dataclass(frozen=True)
class PacketRecord:
    time_ns: int
    version: int
    protocol: int
    src: str
    dst: str
    sport: int
    dport: int
    length: int
    flags: int
    sequence: int
    window: int
    ttl: int
    df: int = 0
    mf: int = 0
    # IP + TCP headers, including options. Zero means unknown/unsafe to merge.
    tcp_header_bytes: int = 0
    acknowledgment: int = 0
    payload_length: int = 0
    ordinal: int | None = None
    sweep_ns: int | None = None
    timestamp_outlier: bool = False


@dataclasses.dataclass
class _Flow:
    identity: int
    origin: tuple[str, int]
    first_ns: int
    last_ns: int
    protocol: int
    # First observed timestamp, in integer microseconds (not the minimum).
    sequence_first_us: int | None = None
    highest_ack: dict = dataclasses.field(default_factory=dict)
    fin_expected: dict = dataclasses.field(default_factory=dict)
    rows: list[list[float]] | None = dataclasses.field(default_factory=list)
    tcp_headers: list[int] = dataclasses.field(default_factory=list)
    # These remain live after the feature prefix has been flushed
    full_n: int = 0
    min_packet_ns: int | None = None
    max_packet_ns: int | None = None


def _json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    """Hash an input PCAP only when explicitly requested (or deduplicating)."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _raw_parse_options(options: PcapOptions) -> dict[str, Any]:
    """Only settings that can change the SQLite raw-flow extraction."""
    settings = {
        "packet_limit": int(options.packet_limit),
        "idle_timeout": float(options.idle_timeout),
        "active_timeout": int(options.active_timeout),
        "include_udp": bool(options.include_udp),
        "protocol_policy": "tcp-udp-icmp-v1",
        "flow_mode": options.flow_mode,
        "parser_backend": options.parser_backend,
        "expiration_check_interval": DARKFLOW_EXPIRATION_CHECK_INTERVAL,
        "reopen_policy": "any-ip-flow-after-export-v2",
        "timeout_policy": "strict-whole-seconds-tcp-udp-icmp-v2",
        "timestamp_policy": ("native-capture-clock-v1" if options.parser_backend == "darkflow"
                             else "stream-prefix-median-day-verified-packet-drop-v3"),
        "timestamp_reference_packets": TIMESTAMP_REFERENCE_PACKETS,
        "timestamp_outlier_days": TIMESTAMP_OUTLIER_DAYS,
    }
    _validate_pcap_options(options)
    if options.parser_backend == "darkflow":
        settings.update(
            native_flow_api_version=DARKFLOW_FLOW_API_VERSION,
        )
    return settings


def _effective_augmentation_config(augmentation) -> dict[str, Any]:
    """Return only TCP augmentation settings that affect this cached view.

    Parameters for disabled augmentations are deliberately omitted. For example,
    changing MSS must not invalidate a cache when Nagle simulation is disabled.
    """
    flags = {
        name: bool(getattr(augmentation, name))
        for name in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    }
    effective: dict[str, Any] = {
        "target_seq_len": int(augmentation.target_seq_len),
        "drop_seq_len": int(augmentation.drop_seq_len),
        **flags,
    }
    enabled = any(flags.values())
    if not enabled:
        return effective

    effective["simulation_seeds"] = [
        int(value) for value in augmentation.simulation_seeds
    ]
    sample_limit = augmentation.simulation_samples_perclass
    effective["simulation_samples_perclass"] = (
        None if sample_limit is None or int(sample_limit) <= 0 else int(sample_limit)
    )
    effective["seed"] = augmentation.seed

    if any(
        flags[name]
        for name in (
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    ):
        effective["max_rate"] = float(augmentation.max_rate)

    if flags["simulate_nagle"]:
        effective["max_rtt"] = float(augmentation.max_rtt)
        effective["mss"] = int(augmentation.mss)

    if flags["simulate_packet_duplication"]:
        effective["anomaly_delay"] = float(augmentation.anomaly_delay)
        effective["anomaly_probability"] = float(augmentation.anomaly_probability)
        effective["loc"] = float(augmentation.loc)
        effective["scale"] = float(augmentation.scale)

    return effective


def _raw_cache_identity(
    root: Path, source: dict[str, Any], options: PcapOptions
) -> dict[str, Any]:
    """Stable raw-cache identity without hashing generated cache files or code."""
    return {
        "schema": SCHEMA,
        "raw_cache_version": RAW_CACHE_VERSION,
        "source": str(root / source["path"]),
        "stat": {key: source[key] for key in ("size", "mtime_ns")},
        # Present only for the opt-in fingerprint=sha256 mode.
        "sha256": source.get("sha256"),
        "parser_options": _raw_parse_options(options),
    }


def _stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _class_id(value: str | int) -> int:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < len(CLASS_NAMES)
    ):
        return value
    normalized = re.sub(r"[^a-z0-9]", "", str(value).lower())
    if normalized in _ALIASES:
        return _ALIASES[normalized]
    raise ValueError(
        f"Invalid class {value!r}; use one of {CLASS_NAMES} or integer 0..7"
    )


def infer_label(relative: str, overrides: dict[str, Any] | None = None) -> int | None:
    """Prefix rules take priority over words elsewhere in the filename.

    Overrides use exact paths relative to data_pcap_dir; null means explicitly skip.
    torFacebook / torGoogle / torTwitter are intentionally NOT guessed.
    """
    overrides = overrides or {}
    if relative in overrides:
        value = overrides[relative]
        return None if value is None else _class_id(value)

    path = Path(relative)
    stem = re.sub(r"[\s_-]+", "-", path.stem.strip().lower())
    match = re.match(
        r"^(?:tor-)?(file-transfer|browsing|email|audio|video|voip|chat|mail|ftp|p2p)(?=\d|-|$)",
        stem,
    )
    if match:
        return _class_id(match.group(1))
    if re.match(r"^(?:tor-?)?spotify", stem):
        return 5
    if re.match(r"^(?:tor-?)?(?:vimeo|youtube)", stem):
        return 6
    if re.match(r"^torrent(?=\d|-|$)", stem):
        return 4

    # Class-folder layouts are optional; ignore the dataset root itself
    for part in reversed(path.parts[:-1]):
        normalized = re.sub(r"[^a-z0-9]", "", part.lower())
        if normalized in _ALIASES:
            return _ALIASES[normalized]
    raise ValueError(
        f"No reliable label for {relative!r}; add it to `--pcap_label_map`"
    )


def _inventory(root: Path, options: PcapOptions) -> list[dict[str, Any]]:
    overrides: dict[str, Any] = {}
    if options.label_map:
        with Path(options.label_map).expanduser().open(encoding="utf-8") as stream:
            overrides = json.load(stream)
        if not isinstance(overrides, dict):
            raise ValueError(
                "`pcap_label_map` must contain a JSON object: relative_path -> label/null"
            )
    candidates = root.rglob("*") if options.recursive else root.iterdir()
    records = []
    for path in sorted(candidates):
        if not path.is_file() or path.suffix.lower() not in {".pcap", ".pcapng"}:
            continue

        relative = path.relative_to(root).as_posix()
        if options.unlabeled:
            # Optional map is an exclusion list only: null skips a file
            # Never infer or retain a true class for auxiliary traffic
            label = (
                None
                if relative in overrides and overrides[relative] is None
                else UNLABELED_ID
            )
        else:
            try:
                label = infer_label(relative, overrides)
            except ValueError:
                if options.strict_labels:
                    raise
                LOG.warning("[PCAP SKIP] unknown label: %s", relative)
                continue

        if label is None:
            LOG.info("[PCAP SKIP] explicitly excluded: %s", relative)
            continue

        record = {"path": relative, "label": label, **_stat(path)}
        if options.fingerprint == "sha256":
            record["sha256"] = _file_sha256(path)
            if _stat(path) != {k: record[k] for k in ("size", "mtime_ns")}:
                raise RuntimeError(f"PCAP changed while hashing: {path}")

        records.append(record)

    if not records:
        raise ValueError(
            f"No eligible .pcap/.pcapng files in {root}; recursive={options.recursive}"
        )

    return records


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextlib.contextmanager
def _build_lock(path: Path):
    # The supplied environment is Linux. `flock` also releases locks after crashes.
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError(
            "This cache lock implementation requires Linux/macOS (fcntl)"
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _deduplicate(root: Path, records: list[dict[str, Any]], cache: Path, enabled: bool):
    if not enabled:
        return records, []
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["size"]].append(record)
    index_path = cache / "source_hashes.json"
    try:
        hash_index = json.loads(index_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        hash_index = {}
    kept, duplicates = [], []
    for group in groups.values():
        seen: dict[str, dict[str, Any]] = {}
        for record in group:
            if len(group) == 1:
                kept.append(record)
                continue
            key = _digest({"root": str(root), **record})
            fingerprint = record.get("sha256") or hash_index.get(key)
            if not fingerprint:
                LOG.info("[HASH] duplicate-size candidate: %s", record["path"])
                fingerprint = _file_sha256(root / record["path"])
                if _stat(root / record["path"]) != {
                    k: record[k] for k in ("size", "mtime_ns")
                }:
                    raise RuntimeError("PCAP changed while checking duplicates")
                hash_index[key] = fingerprint
            previous = seen.get(fingerprint)
            if previous is None:
                seen[fingerprint] = record
                kept.append(record)
            elif previous["label"] != record["label"]:
                raise ValueError(
                    f"Identical PCAPs have conflicting labels: {previous['path']} and {record['path']}"
                )
            else:
                duplicates.append(
                    {
                        "skipped": record["path"],
                        "kept": previous["path"],
                        "sha256": fingerprint,
                    }
                )
                LOG.warning(
                    "[DUPLICATE SKIP] %s == %s", record["path"], previous["path"]
                )
    _atomic_json(index_path, hash_index)
    return sorted(kept, key=lambda item: item["path"]), duplicates


def _update_capture_stats(capture, time_ns: int | None, *, outlier=False) -> None:
    if capture is None:
        return
    capture["packet_count"] += 1
    if time_ns is None:
        capture["timestamp_invalid_packet_count"] = capture.get("timestamp_invalid_packet_count", 0) + 1
        capture["timestamp_outlier_packet_count"] = capture.get("timestamp_outlier_packet_count", 0) + 1
        return
    lo, hi = capture["first_ns"], capture["last_ns"]
    if outlier:
        capture["timestamp_outlier_packet_count"] = capture.get("timestamp_outlier_packet_count", 0) + 1
    else:
        capture["first_ns"] = time_ns if lo is None else min(lo, time_ns)
        capture["last_ns"] = time_ns if hi is None else max(hi, time_ns)
    previous = capture.get("_last_seen_ns")
    if previous is not None and time_ns < previous:
        capture["timestamp_regressions"] += 1
        capture["max_backward_ns"] = max(capture["max_backward_ns"], previous - time_ns)
    capture["_last_seen_ns"] = time_ns


class PcapReadError(RuntimeError):
    """A capture-format failure, not an ABI, configuration or storage error."""


class TimestampReferenceError(PcapReadError):
    """Unreliable time reference; reject this capture rather than retrying a decoder."""


class DarkFlowUnavailableError(RuntimeError):
    """The optional DarkFlow binding is missing or has an incompatible ABI."""


def _read_native_capture(path, read, *args, **kwargs):
    """Translate only the CaptureReader format errors exposed as PyRuntimeError."""
    try:
        return read(*args, **kwargs)
    except RuntimeError as exc:
        message = str(exc)
        if message.startswith(("Ambiguous PCAP timestamp eras:", "Unstable PCAP timestamp reference:")):
            raise TimestampReferenceError(message) from exc
        # Header creation can also wrap pcap-parser's ReadError. Do not
        # classify an explicit I/O failure as damaged capture contents.
        header_error = (
            message.startswith(f"{path} is not a pcap or pcapng file:")
            or message.startswith(f"cannot read the header of {path}:")
        )
        if header_error:
            detail = message.rsplit(":", 1)[-1]
            if re.search(r"read[ _-]?error|i/?o[ _-]?error", detail, re.I):
                raise
        if (
            re.match(
                r"^(?:corrupt (?:record|interface|packet) at offset \d+:|"
                r"corrupt file:|capture ends inside record at offset \d+|"
                r"unsupported obsolete pcapng Packet Block at offset \d+|"
                r"unsupported PCAP linktype \d+)", message
            )
            or header_error
            or message == f"{path} does not start with a capture file header"
            or message == "capture timestamp outside signed nanosecond range"
        ):
            raise PcapReadError(message) from exc
        raise


def _load_darkflow_native():
    # Lazy import: existing raw/view cache hits and non-PCAP workflows need
    # neither Rust nor the extension installed.
    try:
        darkflow_native = importlib.import_module("darkflow_native")
    except ImportError as exc:
        raise DarkFlowUnavailableError(
            "DarkFlow Python extension is required for PCAP extraction. "
            "Run scripts/install_darkflow_binding.sh from the Hypertor checkout "
            "(or explicitly use --pcap_backend=scapy for the Scapy backend)."
        ) from exc
    if (
        getattr(darkflow_native, "API_VERSION", None) != DARKFLOW_API_VERSION
        or tuple(getattr(darkflow_native, "FEATURE_NAMES", ())) != FEATURE_NAMES
    ):
        raise DarkFlowUnavailableError(
            "Incompatible darkflow_native ABI/schema; rebuild the binding"
        )
    return darkflow_native


def _iter_packet_records(path, capture=None, *, include_udp=True,
                         parser_backend="scapy", with_native=False, progress_callback=None):
    if parser_backend != "scapy":
        raise ValueError("DarkFlow extraction must use FlowReader, not packet replay")
    return _iter_scapy_packet_records(path, capture, include_udp=include_udp,
                                    with_native=with_native, progress_callback=progress_callback)


def _is_classic_pcap(path):
    with Path(path).open("rb") as stream:
        return stream.read(4) in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4",
                                  b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")


# Placeholder keeps the capture ordinal when a structurally complete record
# has an invalid timestamp fraction. It must never reach a packet decoder.
_INVALID_TIMESTAMP_PACKET = object()


def _checked_scapy_packets(path, reader, capture=None, *, drop_bad_timestamps=False):
    """Validate each classic record on Scapy's own stream before decoding it.

    No parallel header traversal: peek at the header in the same buffered file
    that PcapReader consumes. PCAPNG keeps Scapy's own framing.
    """
    if not _is_classic_pcap(path):
        yield from reader
        return
    stream = reader.f  # PcapReader has already consumed the global header.
    unpack = struct.Struct(reader.endian + "IIII").unpack
    fraction_limit = 1_000_000_000 if reader.nano else 1_000_000
    size = os.fstat(stream.fileno()).st_size
    valid = 0
    while True:
        offset = stream.tell()
        # peek() can return fewer than 16 bytes at a buffer boundary; in that
        # case read/rewind just the header, never traverse payloads twice.
        record = stream.peek(16)[:16] if hasattr(stream, "peek") else b""
        if len(record) < 16:
            record = stream.read(16)
            stream.seek(offset)
        if not record:
            return
        reason = None
        truncated = len(record) != 16
        if truncated:
            reason = "incomplete record header"
        else:
            _, fraction, caplen, _ = unpack(record)
            if caplen > 262_144:
                reason = f"capture length {caplen} exceeds 262144"
            elif caplen > size - offset - 16:
                reason = "incomplete record payload"
                truncated = True
            elif fraction >= fraction_limit:
                if drop_bad_timestamps:
                    # The length and file boundary are valid. Skip just this
                    # record, without normalizing an invalid fractional time.
                    stream.seek(offset + 16 + caplen)
                    valid += 1
                    yield _INVALID_TIMESTAMP_PACKET
                    continue
                reason = "timestamp fraction out of range"
        if reason is not None:
            if not valid and not truncated:
                raise PcapReadError(f"corrupt record at offset {offset}: {reason}")
            if capture is not None:
                capture["prefix_only"] = True
                capture["prefix_stop_reason"] = reason
                capture["truncated_tail_offset" if truncated else "corrupt_record_offset"] = offset
            LOG.warning("[SCAPY PCAP PREFIX ONLY] %s | offset=%d | reason=%s | retained_complete_packets=%d",
                        path, offset, reason, valid)
            return
        try:
            packet = next(reader)
        except (StopIteration, EOFError) as exc:
            raise PcapReadError("Scapy stopped before a complete validated record") from exc
        if stream.tell() != offset + 16 + caplen:
            raise PcapReadError(f"Scapy record boundary mismatch at offset {offset}")
        valid += 1
        yield packet


class _TimestampHistogram:
    """All record dates, not packet payloads: memory O(distinct UTC days)."""
    def __init__(self):
        self.days = {}
        self.total = 0

    def observe(self, ns):
        day = ns // TIMESTAMP_DAY_NS
        entry = self.days.get(day)
        if entry is None:
            self.days[day] = [1, self.total, ns]
        else:
            entry[0] += 1
        self.total += 1

    def reference(self):
        if not self.total:
            return None, None
        cumulative = 0
        for day, (count, _, _) in sorted(self.days.items()):
            cumulative += count
            if cumulative > (self.total - 1) // 2:
                break
        inliers = [v for d, v in self.days.items() if abs(d - day) <= TIMESTAMP_OUTLIER_DAYS]
        if sum(v[0] for v in inliers) * 2 <= self.total:
            raise TimestampReferenceError("Ambiguous PCAP timestamp eras: no majority within the trusted window")
        return day, min(inliers, key=lambda v: v[1])[2]

    def validate(self, initial_day):
        final_day, _ = self.reference()
        if initial_day is None and final_day is not None:
            raise TimestampReferenceError(
                "Unstable PCAP timestamp reference: no valid timestamps in prefix; no cache published")
        if any((abs(day - initial_day) <= TIMESTAMP_OUTLIER_DAYS) !=
               (abs(day - final_day) <= TIMESTAMP_OUTLIER_DAYS) for day in self.days):
            raise TimestampReferenceError(
                f"Unstable PCAP timestamp reference: prefix UTC day {initial_day}, "
                f"full median UTC day {final_day}; classification changed; no cache published")


def _timestamp_reference(timestamps):
    histogram = _TimestampHistogram()
    for ns in timestamps:
        histogram.observe(ns)
    return histogram.reference()


def _packet_timestamp_ns(packet):
    if packet is _INVALID_TIMESTAMP_PACKET:
        return None
    try:
        return int(packet.time * 1_000_000_000)
    except (ArithmeticError, AttributeError, TypeError, ValueError):
        # Missing/non-finite timestamp (e.g. a malformed PCAPNG record).
        return None


def _buffered_timestamp_packets(packets):
    """Decode once, keep at most 4096 initial packets, verify at EOF.

    Outputs are provisional until the iterator is exhausted successfully.
    """
    source = iter(packets)
    histogram = _TimestampHistogram()
    prefix = []
    for packet in itertools.islice(source, TIMESTAMP_REFERENCE_PACKETS):
        ns = _packet_timestamp_ns(packet)
        if ns is not None:
            histogram.observe(ns)
        prefix.append((packet, ns))
    reference_day, first_inlier = histogram.reference()
    for packet, ns in prefix:
        yield packet, ns, reference_day, first_inlier
    prefix.clear()
    for packet in source:
        ns = _packet_timestamp_ns(packet)
        if ns is not None:
            histogram.observe(ns)
        yield packet, ns, reference_day, first_inlier
    histogram.validate(reference_day)


def _trusted_packet_time(raw_ns, reference_day):
    """Flag an extreme timestamp without synthesizing a replacement time."""
    outlier = (reference_day is not None and
               abs(raw_ns // TIMESTAMP_DAY_NS - reference_day) > TIMESTAMP_OUTLIER_DAYS)
    return raw_ns, outlier


def _iter_scapy_packet_records(
    path: Path,
    capture: dict[str, Any] | None = None,
    *,
    include_udp: bool = True,
    with_native: bool = False,
    progress_callback=None,
) -> Iterator[PacketRecord | tuple[PacketRecord, Any]]:
    # Import locally so the partitioning and reporting code can also be tested
    # using decoded PacketRecords without requiring a capture decoder.
    try:
        from scapy.all import IP, IPv6, TCP, UDP, PcapReader
        from scapy.layers.inet6 import IPv6ExtHdrFragment
        from scapy.error import Scapy_Exception
    except ImportError as exc:
        raise PcapReadError(
            "Scapy is required for the configured PCAP fallback/parser but is unavailable"
        ) from exc

    try:
        reader = PcapReader(str(path))
    except Scapy_Exception as exc:
        raise PcapReadError(f"Scapy cannot open capture: {exc}") from exc
    try:
        with reader as packets:
            packet_count = 0
            next_sweep = None
            pending_sweep = None
            for packet, raw_ns, reference_day, _first_inlier in _buffered_timestamp_packets(
                    _checked_scapy_packets(path, packets, capture, drop_bad_timestamps=True)):
                packet_count += 1
                if raw_ns is None:
                    _update_capture_stats(capture, None, outlier=True)
                    if progress_callback is not None:
                        progress_callback(packet_count)
                    continue
                # Outlier records must not drive timeouts or expiration sweeps.
                time_ns, outlier = _trusted_packet_time(raw_ns, reference_day)
                if not outlier:
                    clock = time_ns // 1000 * 1000
                    if next_sweep is None or clock >= next_sweep:
                        pending_sweep = clock if pending_sweep is None else max(pending_sweep, clock)
                        next_sweep = clock + DARKFLOW_EXPIRATION_CHECK_INTERVAL * 1_000_000_000
                # Include all captured records, including non-IP traffic in capture statistics.
                _update_capture_stats(capture, raw_ns, outlier=outlier)
                if progress_callback is not None:
                    progress_callback(packet_count)

                # Walk to the outer IP layer, then follow its actual protocol.
                # Recursive getlayer(TCP) can accidentally pick a quoted or
                # tunneled inner connection instead of the outer UDP packet.
                ip = packet
                while not isinstance(ip, (IP, IPv6)):
                    if not ip.payload or ip.payload is ip:
                        break
                    ip = ip.payload
                if not isinstance(ip, (IP, IPv6)):
                    continue
                ipv4 = isinstance(ip, IP)
                transport = ip.payload
                if ipv4:
                    if int(ip.frag) != 0:
                        continue
                    protocol = int(ip.proto)
                    ipflags = int(ip.flags)
                else:
                    protocol = int(ip.nh)
                    ipflags = 2  # Native IPv6 DF convention.
                    for _ in range(8):
                        if protocol not in (0, 43, 44, 51, 60, 135, 139, 140):
                            break
                        if not hasattr(transport, "nh"):
                            break
                        if isinstance(transport, IPv6ExtHdrFragment):
                            if int(transport.offset) != 0:
                                break
                            ipflags = int(bool(transport.m))
                        protocol = int(transport.nh)
                        transport = transport.payload
                if protocol == 6 and isinstance(transport, TCP):
                    flags, sequence, window = int(transport.flags), int(transport.seq), int(transport.window)
                elif include_udp and protocol == 17 and isinstance(transport, UDP):
                    flags = sequence = window = 0
                elif protocol in (1, 58) and len(bytes(transport)) >= 4:
                    # RustiFlow's shared PacketFeatures decoder admits ICMPv4
                    # and ICMPv6 as flows. They have no transport ports or
                    # TCP-only sequence/window fields.
                    flags = sequence = window = 0
                else:
                    continue

                ip_total_length = getattr(ip, "len", None) if ipv4 else None
                ip_header_length = int(getattr(ip, "ihl", 5) or 5) * 4
                valid_ip_length = (
                    ip_total_length is not None
                    and int(ip_total_length) >= ip_header_length
                )
                captured_ip_length = len(ip.original or bytes(ip))
                # Use declared L3 length, not link padding or snaplen, in both backends.
                if ipv4:
                    if not valid_ip_length:
                        continue
                    packet_length = int(ip_total_length)
                else:
                    packet_length = min(65535, 40 + int(ip.plen))
                # Only merge when both headers are known and the entire IP packet
                # was captured. Fragmented/truncated packets remain untouched.
                tcp_header_bytes = 0
                if protocol == 6 and transport.underlayer is ip and ipv4:
                    ip_words = int(ip.ihl or 0)
                    tcp_words = int(transport.dataofs or 0)
                    header = 4 * (ip_words + tcp_words)
                    if (
                        valid_ip_length and 5 <= ip_words <= 15
                        and 5 <= tcp_words <= 15 and not int(ip.frag)
                        and not (ipflags & 1)
                        and header <= packet_length <= captured_ip_length
                    ):
                        tcp_header_bytes = header
                payload_length = 0
                if protocol == 6:
                    captured_transport = len(transport.original or bytes(transport))
                    if ipv4:
                        captured_transport = min(captured_transport, max(0, packet_length - ip_header_length))
                    payload_length = max(0, captured_transport - max(20, int(transport.dataofs or 5) * 4))
                record = PacketRecord(
                    time_ns=time_ns,
                    version=4 if ipv4 else 6,
                    protocol=protocol,
                    src=str(ip.src),
                    dst=str(ip.dst),
                    sport=int(getattr(transport, "sport", 0) or 0),
                    dport=int(getattr(transport, "dport", 0) or 0),
                    # Darkflow's IPv4 PacketFeatures.length is the IP total_length.
                    # Do not include the Ethernet header as CICFlowMeter's len(packet) does.
                    length=packet_length,
                    flags=flags,
                    sequence=sequence,
                    window=window,
                    ttl=int(ip.ttl if ipv4 else ip.hlim),
                    df=int(bool(ipflags & 2)),
                    mf=int(bool(ipflags & 1)),
                    acknowledgment=int(transport.ack) if protocol == 6 else 0,
                    payload_length=payload_length,
                    ordinal=packet_count - 1,
                    sweep_ns=None if outlier else pending_sweep,
                    tcp_header_bytes=tcp_header_bytes,
                    timestamp_outlier=outlier,
                )
                if not outlier:
                    pending_sweep = None
                yield (record, packet) if with_native else record
    except (Scapy_Exception, EOFError, ValueError) as exc:
        raise PcapReadError(f"Scapy cannot decode capture: {exc}") from exc


def _flow_events(packets, options: PcapOptions, inventory=None):
    """Mirror FlowTable/BasicFlow after rejecting flagged Scapy records.

    A live tuple is reused until active/idle expiry or TCP teardown. Any
    subsequent transport packet can start a fresh instance, even midstream.
    """
    _validate_pcap_options(options)
    active = {}
    second = 1_000_000_000
    next_check = None

    def expired(flow, now):
        # Rust uses saturating elapsed microseconds, integer division by one
        # second, then strict >. E.g. idle=5 expires at 6s, not 5s + 1us.
        def elapsed_seconds(start):
            return min(max(0, (now - start) // 1000), 2**63 - 1) // 1_000_000
        return (elapsed_seconds(flow.first_ns) > options.active_timeout
                or elapsed_seconds(flow.last_ns) > options.idle_timeout)

    def acknowledges(ack, expected):
        return ack is not None and ((ack - expected) & 0xffffffff) < 0x80000000

    for ordinal, (packet, native) in enumerate(packets):
        if (
            packet.protocol not in (1, 6, 17, 58)
            or (packet.protocol == 17 and not options.include_udp)
        ):
            continue
        protocol_name = {1: "icmp", 6: "tcp", 17: "udp", 58: "icmpv6"}[packet.protocol]
        if inventory is not None:
            inventory["decoded_flow_packet_count"] = inventory.get("decoded_flow_packet_count", 0) + 1
            # Keep the legacy key for consumers of older reports; it now
            # counts every admitted IP flow protocol, including ICMP.
            inventory["decoded_transport_packet_count"] = inventory.get("decoded_transport_packet_count", 0) + 1
            decoded_counts = inventory.setdefault("decoded_protocol_packet_counts", {})
            decoded_counts[protocol_name] = decoded_counts.get(protocol_name, 0) + 1
        if packet.timestamp_outlier:
            # Before membership, direction, TCP state, packet limit or timeout
            # processing. The original capture ordinal is not renumbered.
            if inventory is not None:
                inventory["timestamp_excluded_flow_packet_count"] = inventory.get(
                    "timestamp_excluded_flow_packet_count", 0) + 1
                inventory["timestamp_excluded_transport_packet_count"] = inventory.get(
                    "timestamp_excluded_transport_packet_count", 0) + 1
            continue
        if inventory is not None:
            inventory["accepted_flow_packet_count"] = inventory.get("accepted_flow_packet_count", 0) + 1
            accepted_counts = inventory.setdefault("protocol_packet_counts", {})
            accepted_counts[protocol_name] = accepted_counts.get(protocol_name, 0) + 1
        now = packet.time_ns // 1000 * 1000
        sweep = packet.sweep_ns
        if packet.ordinal is None and (next_check is None or now >= next_check):
            sweep = now
            next_check = now + DARKFLOW_EXPIRATION_CHECK_INTERVAL * second
        if sweep is not None:
            for key, old in list(active.items()):
                if expired(old, sweep):
                    del active[key]
                    yield old, None, None
        src, dst = (packet.src, packet.sport), (packet.dst, packet.dport)
        key = (packet.version, packet.protocol, *sorted((src, dst)))
        tcp = packet.protocol == 6
        syn_ack = tcp and packet.flags & 0x12 == 0x12
        flow = active.get(key)
        if flow is not None and expired(flow, now):
            del active[key]
            yield flow, None, None
            flow = None
        if flow is None:
            flow = _Flow(packet.ordinal if packet.ordinal is not None else ordinal,
                         dst if syn_ack else src, now, now, packet.protocol)
            active[key] = flow
        flow.first_ns = min(flow.first_ns, now)
        flow.last_ns = max(flow.last_ns, now)
        flow.min_packet_ns, flow.max_packet_ns = flow.first_ns, flow.last_ns
        flow.full_n += 1
        yield flow, packet, native
        if tcp:
            if packet.flags & 16:
                prev = flow.highest_ack.get(src)
                if prev is None or acknowledges(packet.acknowledgment, prev):
                    flow.highest_ack[src] = packet.acknowledgment
            if packet.flags & 1:
                flow.fin_expected.setdefault(dst, (packet.sequence + packet.payload_length + 1) & 0xffffffff)
            if packet.flags & 4 or (len(flow.fin_expected) == 2 and all(
                acknowledges(flow.highest_ack.get(endpoint), expected)
                for endpoint, expected in flow.fin_expected.items()
            )):
                del active[key]
                yield flow, None, None
    for flow in active.values():
        yield flow, None, None


def _flow_duration_ns(flow: _Flow, options: PcapOptions) -> int:
    return flow.last_ns - flow.first_ns


def _feature_row(flow: _Flow, packet: PacketRecord) -> list[float]:
    """Store native-style signed relative microseconds; clamp only in model views."""
    now = packet.time_ns // 1000
    if flow.sequence_first_us is None:
        flow.sequence_first_us = now
    return [
        1 if (packet.src, packet.sport) == flow.origin else -1,
        packet.length, now - flow.sequence_first_us, packet.window,
        *(int(bool(packet.flags & mask)) for mask in (1, 2, 4, 8, 16, 32, 128, 64)),
        packet.ttl, packet.df, packet.mf,
    ]


def _validate_pcap_options(options):
    if options.parser_backend not in PARSER_BACKENDS or options.fallback_backend not in FALLBACK_BACKENDS:
        raise ValueError("Unknown PCAP backend or fallback backend")
    active_timeout = options.active_timeout
    if not np.isfinite(active_timeout) or active_timeout < 0 or int(active_timeout) != active_timeout or active_timeout > 2**63 // 1_000_000:
        raise ValueError("PCAP active_timeout must be whole nonnegative seconds")
    idle = options.idle_timeout
    if not math.isfinite(idle) or idle < 0 or idle != int(idle) or idle >= 2**64:
        raise ValueError("PCAP idle_timeout must be whole nonnegative seconds")
    if options.packet_limit < 1:
        raise ValueError("PCAP packet_limit must be positive")


def _load_darkflow_flow_native():
    module = _load_darkflow_native()
    if (
        getattr(module, "FLOW_API_VERSION", None) != DARKFLOW_FLOW_API_VERSION
        or not hasattr(module, "FlowReader")
    ):
        raise DarkFlowUnavailableError(
            "DarkFlow flow-level ABI missing/incompatible; rebuild the binding"
        )
    return module


def _native_flow_reader(path, options):
    _validate_pcap_options(options)
    return _read_native_capture(
        path, _load_darkflow_flow_native().FlowReader,
        str(path),
        active_timeout=int(options.active_timeout),
        idle_timeout=int(options.idle_timeout),
        expiration_check_interval=DARKFLOW_EXPIRATION_CHECK_INTERVAL,
        include_udp=options.include_udp,
        packet_limit=options.packet_limit,
    )


def _native_flow_values(flow, packet_limit):
    """Validate the flow ABI and return the native feature BLOB unchanged."""
    fid, protocol, full_n, first, last, cause, data, headers, ordinals = flow
    n = min(full_n, packet_limit)
    index = np.frombuffer(ordinals, dtype="<u8")
    if (
        full_n < 1 or fid < 0 or protocol not in (1, 6, 17, 58) or last < first
        or len(data) != LEN_FEATURES * n * 8 or len(headers) != n
        or len(index) != min(full_n, max(packet_limit, 5))
        or index[0] != fid or np.any(index[1:] <= index[:-1])
    ):
        raise RuntimeError(f"Invalid DarkFlow native flow: {fid}")
    return fid, n, data, headers, full_n, (last - first) * 1000, protocol, first, last, cause, ordinals


def _extract_native_flows(connection, path, options, capture, progress):
    """Persist finalized Rust flows; never invoke the Python partitioner."""
    connection.execute(
        "CREATE TABLE native_flow_meta (id INTEGER PRIMARY KEY, "
        "first_us INTEGER NOT NULL, last_us INTEGER NOT NULL, "
        "expire_cause TEXT NOT NULL, ordinals BLOB NOT NULL)"
    )
    reader = _native_flow_reader(path, options)
    count = processed = 0
    done = False
    # A record may belong to only one finalized flow. Validate the retained
    # ordinal prefixes across all batches, not just within each exported flow.
    connection.execute("CREATE TEMP TABLE native_prefix_ordinals (ordinal INTEGER PRIMARY KEY)")
    while not done:
        flows, stats, done = _read_native_capture(path, reader.read_batch)
        for flow in flows:
            fid, n, data, headers, full_n, duration, protocol, first, last, cause, ordinals = (
                _native_flow_values(flow, options.packet_limit)
            )
            indices = np.frombuffer(ordinals, dtype="<u8")
            if int(indices[-1]) >= int(stats[0]):
                raise RuntimeError(f"DarkFlow ordinal outside capture records: {fid}")
            connection.execute("INSERT INTO flows VALUES (?, ?, ?, ?)", (fid, n, data, headers))
            connection.executemany("INSERT INTO native_prefix_ordinals VALUES (?)",
                                   ((int(i),) for i in indices))
            connection.execute("INSERT INTO flow_stats VALUES (?, ?, ?, ?)", (fid, full_n, duration, protocol))
            connection.execute("INSERT INTO native_flow_meta VALUES (?, ?, ?, ?, ?)", (fid, first, last, cause, ordinals))
            processed += full_n
            count += 1
        (capture["packet_count"], capture["accepted_packet_count"], capture["first_ns"],
         capture["last_ns"], capture["timestamp_regressions"], capture["max_backward_ns"]) = stats
        # ABI 3 admits TCP, optional UDP, and ICMPv4/v6 packets. Refuse a stale
        # handshake-gated reader even if it advertises a compatible ABI.
        if getattr(reader, "discarded_continuation_packet_count", 0):
            raise DarkFlowUnavailableError("Incompatible DarkFlow lifecycle: discarded continuations")
        capture["decoded_flow_packet_count"] = capture["accepted_packet_count"]
        capture["accepted_flow_packet_count"] = capture["accepted_packet_count"]
        capture["decoded_transport_packet_count"] = capture["accepted_packet_count"]
        progress(capture["packet_count"], capture["accepted_packet_count"], count,
                 completed_packets=processed,
                 pending_flows=getattr(reader, "pending_flow_counts", None))
    connection.execute("DROP TABLE native_prefix_ordinals")
    counts = getattr(reader, "protocol_packet_counts", None)
    if counts is not None:
        capture["protocol_packet_counts"] = dict(
            zip(("tcp", "udp", "icmp", "icmpv6"), map(int, counts))
        )
        capture["decoded_protocol_packet_counts"] = dict(capture["protocol_packet_counts"])
    capture["timestamp_outlier_packet_count"] = int(getattr(reader, "timestamp_outlier_packet_count", 0))
    capture["_timestamp_quarantined_ids"] = set(getattr(reader, "timestamp_quarantined_flow_ids", ()))
    if processed != capture["accepted_packet_count"]:
        raise RuntimeError("DarkFlow flow/packet inventory mismatch; no cache published")
    # The native reader has already validated and retained every complete
    # record. An incomplete final record is a tail-only truncation, so preserve
    # the valid prefix and expose the offset in capture statistics instead of
    # discarding every complete flow from this PCAP.
    tail_offset = getattr(reader, "truncated_tail_offset", None)
    if tail_offset is not None:
        capture["truncated_tail_offset"] = int(tail_offset)
        LOG.warning(
            "[PCAP TRUNCATED TAIL RECOVERED] %s | offset=%d | "
            "retained_complete_packets=%d",
            path,
            tail_offset,
            capture["packet_count"],
        )
    return count, processed


def _extract_to_sqlite(
    path: Path,
    output: Path,
    options: PcapOptions,
    identity: dict[str, Any],
    *,
    progress_interval: float = 5.0,
) -> None:
    """Stream decoded packets; persist each IP-flow prefix without retaining `Scapy` packets.

    Both backends retain independent transport-flow generations; prefix
    truncation never changes a flow's lifetime or count.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=output.stem + ".", suffix=".sqlite.tmp", dir=output.parent
    )
    os.close(fd)
    connection = sqlite3.connect(name)
    count = processed = finalized_packet_count = 0
    capture = {
        "packet_count": 0,
        "first_ns": None,
        "last_ns": None,
        "timestamp_regressions": 0,
        "max_backward_ns": 0,
        "_last_seen_ns": None,
        "discarded_continuation_packet_count": 0,
        "decoded_transport_packet_count": 0,
        "decoded_flow_packet_count": 0,
        "accepted_flow_packet_count": 0,
        "protocol_packet_counts": {},
        "decoded_protocol_packet_counts": {},
        "timestamp_outlier_packet_count": 0,
        "timestamp_excluded_transport_packet_count": 0,
        "timestamp_excluded_flow_packet_count": 0,
        "timestamp_invalid_packet_count": 0,
    }
    initial_stat = _stat(path)
    if initial_stat != identity["stat"]:
        connection.close()
        Path(name).unlink(missing_ok=True)
        raise RuntimeError(f"PCAP changed before parsing: {path}")
    started_at = time.monotonic()
    progress_interval = max(0.0, float(progress_interval))
    last_report_at = started_at
    last_report_packet = 0

    def report_progress(packet_count: int, native_processed=None, native_count=None,
                        *, completed_packets=None, pending_flows=None) -> None:
        nonlocal last_report_at, last_report_packet
        now = time.monotonic()
        if (
            now - last_report_at < progress_interval
            and packet_count - last_report_packet < 25_000
        ):
            return
        elapsed = max(now - started_at, 1e-9)
        accepted = processed if native_processed is None else native_processed
        finalized = finalized_packet_count if completed_packets is None else completed_packets
        capture_span = ((capture["last_ns"] - capture["first_ns"]) / 1e9
                        if capture["first_ns"] is not None else 0.0)
        LOG.info(
            "[RAW BUILD PROGRESS] %s | packets=%d | flow_packets=%d | "
            "completed_flows=%d | pending_packets=%d | discarded_continuations=%d | active/queued_flows=%s | "
            "capture_span_s=%.3f | elapsed=%.1fs | speed=%.0f pkt/s",
            path.name,
            packet_count,
            accepted,
            count if native_count is None else native_count,
            accepted - finalized,
            capture["discarded_continuation_packet_count"],
            pending_flows if pending_flows is not None else "n/a",
            capture_span,
            elapsed,
            packet_count / elapsed,
        )
        last_report_at = now
        last_report_packet = packet_count

    LOG.info(
        "[RAW BUILD START] %s | size=%.2f MiB | mode=%s | backend=%s | udp=%s | packet_limit=%d | idle_s=%s | active_s=%s | sweep_s=%s | tcp_idle_expiration=enabled",
        path.name,
        initial_stat["size"] / (1024 * 1024),
        options.flow_mode,
        options.parser_backend,
        options.include_udp,
        options.packet_limit,
        options.idle_timeout, options.active_timeout, DARKFLOW_EXPIRATION_CHECK_INTERVAL,
    )

    try:
        connection.execute("PRAGMA journal_mode=OFF")  # Unpublished temporary DB only.
        # The database is private until the final atomic rename. Avoid per-page
        # durability work while building it; fsync the completed file below.
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            "CREATE TABLE flows (id INTEGER PRIMARY KEY, n INTEGER NOT NULL, "
            "x BLOB NOT NULL, tcp_headers BLOB NOT NULL)"
        )
        connection.execute("CREATE TABLE meta (json TEXT NOT NULL)")
        connection.execute("CREATE TABLE capture_stats (json TEXT NOT NULL)")
        connection.execute(
            "CREATE TABLE flow_stats (id INTEGER PRIMARY KEY, "
            "packet_count INTEGER NOT NULL, duration_ns INTEGER NOT NULL, "
            "protocol INTEGER NOT NULL)"
        )

        def flush(flow: _Flow) -> None:
            if flow.rows:
                array = np.asarray(flow.rows, dtype="<f8").T.copy(order="C")
                connection.execute(
                    "INSERT INTO flows VALUES (?, ?, ?, ?)",
                    (flow.identity, array.shape[1], array.tobytes(),
                     bytes(flow.tcp_headers)),
                )
                flow.rows = None
                flow.tcp_headers.clear()

        def finish(flow: _Flow) -> None:
            # A flow is finalized once; flushing a full feature prefix is not finalization
            flush(flow)

            assert flow.full_n > 0 and flow.min_packet_ns is not None
            assert flow.max_packet_ns is not None
            connection.execute(
                "INSERT INTO flow_stats VALUES (?, ?, ?, ?)",
                (
                    flow.identity,
                    flow.full_n,
                    _flow_duration_ns(flow, options),
                    flow.protocol,
                ),
            )

        if options.parser_backend == "darkflow":
            count, processed = _extract_native_flows(
                connection, path, options, capture, report_progress
            )
        else:
            packets = _iter_packet_records(
                path,
                capture,
                include_udp=options.include_udp,
                parser_backend=options.parser_backend,
                progress_callback=report_progress,
            )
            for flow, packet, _ in _flow_events(((p, None) for p in packets), options, capture):
                if packet is None:
                    finish(flow)
                    count += 1
                    finalized_packet_count += flow.full_n
                else:
                    processed += 1
                    if flow.rows is not None:
                        flow.rows.append(_feature_row(flow, packet))
                        flow.tcp_headers.append(packet.tcp_header_bytes)
                        if len(flow.rows) >= options.packet_limit:
                            flush(flow)

        # Legacy/native reader quarantine metadata, if supplied. Scapy now
        # rejects only the outlier record before flow admission.
        invalid_ids = capture.pop("_timestamp_quarantined_ids", set())
        removed_packets = 0
        for fid in sorted(invalid_ids):
            row = connection.execute("SELECT packet_count FROM flow_stats WHERE id=?", (fid,)).fetchone()
            if row is None:
                raise RuntimeError(f"Timestamp quarantine references unknown flow: {fid}")
            removed_packets += row[0]
            connection.execute("DELETE FROM flows WHERE id=?", (fid,))
            connection.execute("DELETE FROM flow_stats WHERE id=?", (fid,))
            if options.parser_backend == "darkflow":
                connection.execute("DELETE FROM native_flow_meta WHERE id=?", (fid,))
        count -= len(invalid_ids)
        processed -= removed_packets
        capture.update(timestamp_quarantined_flow_count=len(invalid_ids),
                       timestamp_quarantined_packet_count=removed_packets)
        excluded = capture["timestamp_excluded_transport_packet_count"]
        if capture["timestamp_outlier_packet_count"]:
            LOG.warning("[PCAP TIMESTAMP FILTER] %s | outlier_records=%d | invalid_timestamp_records=%d | excluded_flow_packets=%d | "
                        "quarantined_flows=%d | quarantined_flow_packets=%d | tolerance_days=%d",
                        path.name, capture["timestamp_outlier_packet_count"], capture["timestamp_invalid_packet_count"], excluded,
                        len(invalid_ids), removed_packets, TIMESTAMP_OUTLIER_DAYS)

        # Validate the completed inventory before atomically publishing the DB.
        # Full-flow counts and saved prefix counts are different quantities.
        row_count, full_packets, stored_packets, max_packets, max_duration_ns, capped = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(s.packet_count),0), COALESCE(SUM(f.n),0), "
            "COALESCE(MAX(s.packet_count),0), COALESCE(MAX(s.duration_ns),0), "
            "COALESCE(SUM(s.packet_count > f.n),0) FROM flow_stats s JOIN flows f ON s.id=f.id"
        ).fetchone()
        if (row_count != count or full_packets != processed
                or connection.execute("SELECT COUNT(*) FROM flows").fetchone()[0] != count
                or connection.execute("SELECT COUNT(*) FROM flow_stats").fetchone()[0] != count):
            raise RuntimeError("Raw flow/cache inventory mismatch; no cache published")
        if options.parser_backend == "darkflow" and (
            connection.execute("SELECT COUNT(*) FROM native_flow_meta").fetchone()[0] != count
            or connection.execute(
                "SELECT COUNT(*) FROM native_flow_meta m JOIN flows f ON m.id=f.id"
            ).fetchone()[0] != count
        ):
            raise RuntimeError("Native flow metadata inventory mismatch; no cache published")
        discarded = capture["discarded_continuation_packet_count"]
        decoded = capture["decoded_transport_packet_count"]
        if decoded != processed + discarded + removed_packets + excluded or decoded > capture["packet_count"]:
            raise RuntimeError("IP flow-protocol admission inventory mismatch; no cache published")
        capture.update(stored_packet_count=stored_packets, max_flow_packets=max_packets,
                       max_flow_duration_ns=max_duration_ns, prefix_capped_flows=capped)
        capture_span = ((capture["last_ns"] - capture["first_ns"]) / 1e9
                        if capture["first_ns"] is not None else 0.0)
        LOG.info("[RAW FLOW INVENTORY] %s | capture_span_s=%.3f | flows=%d | "
                 "full_packets=%d | accepted_flow_packets=%d | discarded_continuations=%d | "
                 "timestamp_quarantined_flows=%d | timestamp_quarantined_packets=%d | "
                 "decoded_flow_packets=%d | protocols=%s | decoded_protocols=%s | "
                 "stored_packets=%d | prefix_capped_flows=%d | max_flow_packets=%d | max_flow_duration_s=%.3f",
                 path.name, capture_span, count, full_packets,
                 capture.get("accepted_flow_packet_count", processed + removed_packets),
                 discarded, len(invalid_ids), removed_packets, decoded,
                 capture.get("protocol_packet_counts", {}),
                 capture.get("decoded_protocol_packet_counts", {}),
                 stored_packets, capped, max_packets, max_duration_ns / 1e9)
        capture["flow_count"] = count
        capture["accepted_packet_count"] = processed
        capture.pop("_last_seen_ns", None)
        if capture["timestamp_regressions"]:
            LOG.warning(
                "[PCAP TIMESTAMP ORDER] %s regressions=%d max_backward_ms=%.3f",
                path.name,
                capture["timestamp_regressions"],
                capture["max_backward_ns"] / 1_000_000.0,
            )
        connection.execute("INSERT INTO capture_stats VALUES (?)", (_json(capture),))
        connection.execute("INSERT INTO meta VALUES (?)", (_json(identity),))
        connection.commit()
        if _stat(path) != initial_stat:
            raise RuntimeError(
                f"PCAP changed during parsing: {path}; no cache published"
            )
        connection.close()
        with open(name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(name, output)
        elapsed = max(time.monotonic() - started_at, 1e-9)
        LOG.info(
            "[RAW BUILD DONE] %s | packets=%d | flow_packets=%d | flows=%d | "
            "elapsed=%.1fs | speed=%.0f pkt/s",
            path.name,
            capture["packet_count"],
            processed,
            count,
            elapsed,
            capture["packet_count"] / elapsed,
        )
        LOG.info("[RAW SAVE] %s: %d transport flows", path.name, count)
    finally:
        connection.close()
        Path(name).unlink(missing_ok=True)


def _read_db(path: Path):
    return contextlib.closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    )


def _replay_darkflow_selected(path, database, wanted, encode, options, identity, expected_stats):
    """Replay the exact native flow membership recorded when SQLite was built.

    IDs are first capture-record ordinals, not hash-map/export order. Scan only
    once; decode Scapy objects only for selected prefixes. No Python repartition.
    """
    from scapy.all import PcapReader

    _validate_pcap_options(options)
    if identity.get("sha256") and _file_sha256(path) != identity["sha256"]:
        raise RuntimeError(f"Raw cache/source SHA256 mismatch: {path}")
    requests, pending = {}, {}
    with _read_db(database) as db:
        for fid in sorted(wanted):
            row = db.execute(
                "SELECT first_us,last_us,ordinals FROM native_flow_meta WHERE id=?", (fid,)
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Missing DarkFlow replay metadata: {fid}")
            first, last, blob = row
            full_n, duration, protocol = expected_stats[fid]
            raw, stored_protocol = _load_sequence_and_protocol(database, fid)
            indices = np.frombuffer(blob, dtype="<u8")
            n = min(full_n, options.packet_limit)
            if (
                last < first or (last - first) * 1000 != duration or protocol != stored_protocol
                or raw.shape[1] != n or len(indices) != min(full_n, max(options.packet_limit, 5))
                or not len(indices) or int(indices[0]) != fid or np.any(indices[1:] <= indices[:-1])
            ):
                raise RuntimeError(f"Invalid DarkFlow replay metadata: {fid}")
            # Keep only the first five decoded frames and scalar lengths/times.
            pending[fid] = (raw, [], [], [], len(indices), full_n, protocol, first, last)
            for position, ordinal in enumerate(indices):
                ordinal = int(ordinal)
                if ordinal in requests:
                    raise RuntimeError(f"Duplicate DarkFlow packet ordinal: {ordinal}")
                requests[ordinal] = (fid, position)
    result = {}
    LOG.info("[RAW NATIVE REPLAY START] %s | flows=%d | frames=%d", path.name, len(wanted), len(requests))
    # The sequence partition is already fixed by DarkFlow. Scapy reads the
    # original capture directly; no native frame decoder or second partition.
    with PcapReader(str(path)) as reader:
        for ordinal, packet in enumerate(_checked_scapy_packets(path, reader)):
            if ordinal not in requests:
                continue
            fid, position = requests.pop(ordinal)
            raw, prefix, lengths, times, total, full_n, protocol, first, last = pending[fid]
            ns = int(packet.time * 1_000_000_000)
            if position < raw.shape[1]:
                lengths.append(len(packet))
                times.append(packet.time)
                if raw[2, position] != ns // 1000 - math.floor(times[0] * 1_000_000):
                    raise RuntimeError(f"DarkFlow/Scapy replay timestamp mismatch: {fid}")
            if position < 5:
                prefix.append(packet)
            if position + 1 == total:
                flow = _Flow(
                    fid, ("", 0), first * 1000, last * 1000, protocol,
                    full_n=full_n, min_packet_ns=first * 1000, max_packet_ns=last * 1000,
                )
                result[fid] = encode(flow, raw, prefix, lengths, times)
                del pending[fid]
            if not requests:
                break
    if requests or pending or set(result) != wanted or _stat(path) != identity["stat"]:
        raise RuntimeError(f"DarkFlow native replay inventory mismatch: {path}")
    LOG.info("[RAW NATIVE REPLAY DONE] %s | flows=%d", path.name, len(result))
    return result


def _replay_selected_flows(
    path, database, wanted_ids, encode, *, progress_interval: float = 5.0
):
    """Re-read native packets using the raw DB's partition options.

    encode(flow, raw, first_five, frame_lengths, packet_times) is called only
    after verifying the selected flow against SQLite. Retain no native packet
    objects for unselected flows, and at most five per selected active flow.
    """
    wanted = {int(i) for i in wanted_ids}
    if not wanted:
        return {}
    path, database = Path(path), Path(database)
    with _read_db(database) as db:
        identity = json.loads(db.execute("SELECT json FROM meta").fetchone()[0])
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
        expected_count = db.execute("SELECT COUNT(*) FROM flows").fetchone()[0]
        expected_stats = {}
        ids = sorted(wanted)
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            marks = ",".join("?" for _ in batch)
            expected_stats.update(
                {
                    i: (n, duration, protocol)
                    for i, n, duration, protocol in db.execute(
                        f"SELECT id,packet_count,duration_ns,protocol FROM flow_stats WHERE id IN ({marks})",
                        batch,
                    )
                }
            )
    if (set(expected_stats) != wanted or _stat(path) != identity["stat"]
        or path.resolve() != Path(identity.get("source", "")).resolve()
        or (identity.get("sha256") and _file_sha256(path) != identity["sha256"])):
        raise RuntimeError(f"Raw cache/source mismatch: {database}")

    if identity.get("raw_cache_version") != RAW_CACHE_VERSION:
        raise RuntimeError(f"Outdated raw cache: {database}; rebuild before native replay")
    parser_options = identity.get("parser_options", identity)
    options = PcapOptions(
        **{
            k: parser_options[k]
            for k in ("packet_limit", "idle_timeout", "active_timeout", "include_udp")
        },
        parser_backend=parser_options.get("parser_backend", "scapy"),
    )
    if parser_options != _raw_parse_options(options):
        raise RuntimeError("Raw cache policy changed; rebuild before replay")
    if options.parser_backend == "darkflow":
        return _replay_darkflow_selected(path, database, wanted, encode, options, identity, expected_stats)
    pending, result = {}, {}
    count = processed = 0

    # The replay scans the complete capture, not only packets belonging to the
    # selected test flows. Report raw packet progress so long PCAPs do not look
    # stalled while the flow partitioner is working.
    total_packets = int(capture.get("packet_count", 0))
    total_flow_packets = int(capture.get("accepted_packet_count", 0))
    total_bytes = path.stat().st_size
    progress_interval = max(1.0, float(progress_interval))
    started_at = time.monotonic()
    last_report_at = started_at
    last_report_packet = 0
    raw_packets_seen = 0

    def _duration(seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:d}h{minutes:02d}m{seconds:02d}s"
        if minutes:
            return f"{minutes:d}m{seconds:02d}s"
        return f"{seconds:d}s"

    LOG.info(
        "[RAW REPLAY START] %s | selected_flows=%d/%d | "
        "raw_packets=%d | flow_packets=%d | size=%.2f MiB | mode=%s",
        path.name,
        len(wanted),
        expected_count,
        total_packets,
        total_flow_packets,
        total_bytes / (1024 * 1024),
        options.flow_mode,
    )

    def report_progress(raw_packet_count, force=False):
        nonlocal last_report_at, last_report_packet, raw_packets_seen
        raw_packets_seen = raw_packet_count
        now = time.monotonic()
        if (
            not force
            and now - last_report_at < progress_interval
            and raw_packet_count - last_report_packet < 25_000
        ):
            return

        elapsed = max(now - started_at, 1e-9)
        rate = raw_packet_count / elapsed
        eta = (
            (total_packets - raw_packet_count) / rate
            if total_packets > raw_packet_count and rate > 0
            else 0.0
        )
        raw_pct = (
            min(100.0, 100.0 * raw_packet_count / total_packets)
            if total_packets
            else 100.0
        )
        transport_pct = (
            min(100.0, 100.0 * processed / total_flow_packets)
            if total_flow_packets
            else 100.0
        )
        flow_pct = (
            min(100.0, 100.0 * count / expected_count) if expected_count else 100.0
        )
        selected_pct = 100.0 * len(result) / len(wanted)
        LOG.info(
            "[RAW REPLAY PROGRESS] %s | packets=%d/%d (%.1f%%) | "
            "flow_packets=%d/%d (%.1f%%) | flows=%d/%d (%.1f%%) | "
            "selected=%d/%d (%.1f%%, active=%d) | elapsed=%s | "
            "speed=%.0f pkt/s | ETA=%s",
            path.name,
            raw_packet_count,
            total_packets,
            raw_pct,
            processed,
            total_flow_packets,
            transport_pct,
            count,
            expected_count,
            flow_pct,
            len(result),
            len(wanted),
            selected_pct,
            len(pending),
            _duration(elapsed),
            rate,
            _duration(eta),
        )
        last_report_at = now
        last_report_packet = raw_packet_count

    packets = _iter_packet_records(
        path,
        include_udp=options.include_udp,
        parser_backend=options.parser_backend,
        with_native=True,
        progress_callback=report_progress,
    )
    replay_inventory = {}
    for flow, record, native in _flow_events(packets, options, replay_inventory):
        fid = flow.identity
        if record is not None:
            processed += 1
            if fid not in wanted:
                continue
            rows, prefix, lengths, times = pending.setdefault(fid, ([], [], [], []))
            if len(rows) < options.packet_limit:
                rows.append(_feature_row(flow, record))
                lengths.append(len(native))
                times.append(native.time)
            if len(prefix) < 5:
                prefix.append(native)
            continue
        count += 1
        if fid not in wanted:
            continue
        rows, prefix, lengths, times = pending.pop(fid)
        expected, protocol = _load_sequence_and_protocol(database, fid)
        actual = np.asarray(rows, dtype="<f8").T
        stats = (flow.full_n, _flow_duration_ns(flow, options), flow.protocol)
        if (
            fid in result
            or not np.array_equal(actual, expected)
            or stats != expected_stats[fid]
            or protocol != flow.protocol
        ):
            raise RuntimeError(
                f"Native replay disagrees with raw flow {database.name}:{fid}"
            )
        result[fid] = encode(flow, expected, prefix, lengths, times)
    if replay_inventory.get("timestamp_excluded_transport_packet_count", 0) != capture.get(
            "timestamp_excluded_transport_packet_count", 0):
        raise RuntimeError(f"Timestamp packet-filter inventory mismatch: {path}")
    # The reader invokes callbacks in batches to keep the hot packet loop cheap;
    # use the authoritative capture count for the final 100% report.
    report_progress(total_packets or raw_packets_seen, force=True)
    if (
        count != expected_count
        or count != capture["flow_count"]
        or processed != capture["accepted_packet_count"]
        or replay_inventory.get("discarded_continuation_packet_count", 0) != capture["discarded_continuation_packet_count"]
        or replay_inventory.get("decoded_transport_packet_count", 0) != capture["decoded_transport_packet_count"]
        or set(result) != wanted
        or pending
        or _stat(path) != identity["stat"]
    ):
        raise RuntimeError(f"Native replay inventory mismatch: {path}")
    LOG.info(
        "[RAW REPLAY DONE] %s | selected_flows=%d/%d | packets=%d/%d | elapsed=%s",
        path.name,
        len(result),
        len(wanted),
        raw_packets_seen,
        total_packets,
        _duration(time.monotonic() - started_at),
    )
    return result


def log_pcap_view_hash(identity, dataset, view, path):
    """Log the actual model-specific cache key, on hits and misses alike."""
    LOG.info("[PCAP VIEW HASH] hash=%s | dataset=%s | view=%s | path=%s",
             identity, dataset, view, path)


def _raw_cache(
    root: Path,
    source: dict[str, Any],
    cache: Path,
    options: PcapOptions,
) -> Path:
    identity = _raw_cache_identity(root, source, options)
    output = cache / "raw" / (_digest(identity) + ".sqlite3")
    if output.is_file():
        try:
            with _read_db(output) as connection:
                meta = connection.execute("SELECT json FROM meta").fetchone()
                if meta and json.loads(meta[0]) == identity:
                    connection.execute("SELECT id,n FROM flows LIMIT 1").fetchall()
                    connection.execute(
                        "SELECT id,packet_count,duration_ns,protocol FROM flow_stats LIMIT 1"
                    ).fetchall()
                    row = connection.execute("SELECT json FROM capture_stats").fetchone()
                    if row is None:
                        raise ValueError("missing capture statistics")
                    if options.parser_backend == "darkflow":
                        connection.execute("SELECT id,ordinals FROM native_flow_meta LIMIT 1").fetchall()
                    stats = json.loads(row[0])
                    if stats.get("prefix_only"):
                        LOG.warning("[RAW HIT PREFIX ONLY] %s | reason=%s | offset=%s",
                                    source["path"], stats.get("prefix_stop_reason"),
                                    stats.get("corrupt_record_offset", stats.get("truncated_tail_offset")))
                    LOG.info("[RAW HIT] %s", source["path"])
                    return output
        except (sqlite3.DatabaseError, ValueError):
            pass
        LOG.warning("[RAW INVALID] rebuilding %s", output)
    LOG.info("[RAW MISS] parsing %s", source["path"])
    _extract_to_sqlite(root / source["path"], output, options, identity)
    return output


def _pcap_error_report_path(root, cache, options):
    key = _digest({
        "root": str(root),
        "parser_options": _raw_parse_options(options),
        "fallback_backend": options.fallback_backend,
    })
    return cache / "pcap_errors" / (
        f"{options.parser_backend}-{options.flow_mode}-fallback-{options.fallback_backend}-{key}.json"
    )


def _log_skipped_pcap(error):
    LOG.warning("[PCAP ERROR SKIP] %s | %s", error["path"], error["error"])


def _darkflow_fallback_reason(error: Exception) -> str | None:
    """Retry typed capture-format failures; never downgrade a missing binding."""
    message = str(error)
    if isinstance(error, TimestampReferenceError):
        return None
    if isinstance(error, PcapReadError):
        return message
    if re.search(r"unsupported PCAP linktype \d+", message):
        return message
    if re.search(r"unsupported obsolete pcapng Packet Block at offset \d+", message):
        return message
    return None


def _capture_cache_counts(database: Path) -> tuple[int, int]:
    with _read_db(database) as connection:
        row = connection.execute("SELECT json FROM capture_stats").fetchone()
    if row is None:
        raise ValueError(f"Missing capture statistics in raw cache: {database}")
    capture = json.loads(row[0])
    return int(capture.get("flow_count", 0)), int(capture.get("packet_count", 0))


def _log_fallback_pcap(fallback):
    LOG.warning(
        "[PCAP FALLBACK] %s | DarkFlow -> Scapy/%s | reason=%s | flows=%d packets=%d",
        fallback["path"],
        fallback["flow_mode"],
        fallback["reason"],
        fallback["flow_count"],
        fallback["packet_count"],
    )


def _collect_raw_sources(root, sources, cache, options):
    """Build/reuse independent per-PCAP caches, retrying format errors only.

    A missing/incompatible binding is a setup error, not a broken capture.
    A failed Scapy retry is reported; healthy captures stay native.
    """
    ready, errors, fallbacks = [], [], []
    report = _pcap_error_report_path(root, cache, options)
    completed = False
    try:
        for source in sources:
            try:
                database = _raw_cache(root, source, cache, options)
                effective_source = {
                    **source,
                    "_effective_parser_backend": options.parser_backend,
                    "_effective_flow_mode": options.flow_mode,
                    "_fallback_reason": None,
                }
            except (PcapReadError, DarkFlowUnavailableError) as exc:
                if options.parser_backend == "darkflow" and isinstance(exc, DarkFlowUnavailableError):
                    raise  # Binding v2 must be installed; never switch all captures.
                # Do not silently exclude a file changed during extraction.
                if _stat(root / source["path"]) != {
                    k: source[k] for k in ("size", "mtime_ns")
                }:
                    raise RuntimeError(f"PCAP changed during parsing: {source['path']}") from exc
                fallback_reason = (
                    _darkflow_fallback_reason(exc)
                    if options.parser_backend == "darkflow"
                    and options.fallback_backend == "scapy"
                    else None
                )
                if fallback_reason is not None:
                    fallback_options = dataclasses.replace(
                        options,
                        parser_backend="scapy",
                    )
                    try:
                        database = _raw_cache(root, source, cache, fallback_options)
                    except (PcapReadError, DarkFlowUnavailableError) as fallback_exc:
                        if _stat(root / source["path"]) != {
                            k: source[k] for k in ("size", "mtime_ns")
                        }:
                            raise RuntimeError(
                                f"PCAP changed during Scapy fallback: {source['path']}"
                            ) from fallback_exc
                        error_text = (
                            f"DarkFlow rejected capture ({exc}); Scapy fallback "
                            f"also failed ({fallback_exc})"
                        )
                    else:
                        flow_count, packet_count = _capture_cache_counts(database)
                        fallback = {
                            **source,
                            "absolute_path": str(root / source["path"]),
                            "reason": fallback_reason,
                            "from_parser_backend": "darkflow",
                            "to_parser_backend": "scapy",
                            "requested_flow_mode": options.flow_mode,
                            "flow_mode": fallback_options.flow_mode,
                            "flow_count": flow_count,
                            "packet_count": packet_count,
                        }
                        fallbacks.append(fallback)
                        _log_fallback_pcap(fallback)
                        effective_source = {
                            **source,
                            "_effective_parser_backend": "scapy",
                            "_effective_flow_mode": fallback_options.flow_mode,
                            "_fallback_reason": fallback_reason,
                        }
                        ready.append((effective_source, database))
                        continue
                else:
                    error_text = str(exc)
                offset = re.search(r"\boffset (\d+)\b", str(exc))
                error = {
                    **source,
                    "absolute_path": str(root / source["path"]),
                    "error": error_text,
                    "darkflow_error": str(exc),
                    "offset": int(offset.group(1)) if offset else None,
                }
                errors.append(error)
                _log_skipped_pcap(error)
                continue
            ready.append((effective_source, database))
        completed = True
    finally:
        # Persist even if all files failed or a later non-format error aborts.
        _atomic_json(report, {
            "root": str(root), "parser_options": _raw_parse_options(options),
            "fallback_backend": options.fallback_backend,
            "fallback_count": len(fallbacks), "fallback_pcaps": fallbacks,
            "skipped_count": len(errors), "skipped_pcaps": errors,
            "successful_count": len(ready), "source_count": len(sources),
            "completed": completed,
        })
        LOG.info(
            "[PCAP ERROR REPORT] %s | fallback=%d skipped=%d",
            report,
            len(fallbacks),
            len(errors),
        )
    if not ready:
        raise ValueError(f"No readable PCAP files in {root}; see {report}")
    return ready, errors


def sequence_source_from_manifest(requested_backend, captures):
    """Derive provenance from actual per-capture backend, never from flow mode."""
    if requested_backend not in PARSER_BACKENDS or not captures:
        raise ValueError("Missing/invalid PCAP backend manifest")
    backends = set()
    for row in captures:
        if not isinstance(row, dict) or row.get("flow_mode") != FLOW_MODE:
            raise ValueError("Invalid PCAP flow contract; rebuild the cache")
        backend = row.get("parser_backend")
        if backend not in PARSER_BACKENDS or (
            backend == requested_backend and row.get("fallback_reason") is not None
        ) or (backend != requested_backend and not (
            requested_backend == "darkflow" and backend == "scapy" and row.get("fallback_reason")
        )):
            raise ValueError("Invalid effective PCAP backend/fallback")
        backends.add(backend)
    if requested_backend == "scapy":
        return "scapy_flow"
    if backends == {"darkflow"}:
        return "darkflow_native_flow"
    if backends == {"scapy"}:
        return "scapy_fallback"
    return "darkflow_native_flow_with_scapy_fallback"


def _log_raw_flow_inventory(raw_sources, options: PcapOptions) -> dict[str, int]:
    """Report per-file unfiltered counts, before sampling/length filtering."""
    counts = {}
    for source, database in raw_sources:
        with _read_db(database) as db:
            capture = json.loads(
                db.execute("SELECT json FROM capture_stats").fetchone()[0]
            )
        counts[source["path"]] = int(capture["flow_count"])
        LOG.info(
            "[RAW FLOW COUNT] %s: %d | records=%d accepted=%d rejected=%d discarded_continuations=%d | "
            "timestamp_outliers=%d quarantined_flows=%d quarantined_packets=%d | parser=%s mode=%s fallback=%s",
            source["path"],
            counts[source["path"]],
            capture["packet_count"], capture["accepted_packet_count"],
            capture["packet_count"] - capture["decoded_transport_packet_count"],
            capture["discarded_continuation_packet_count"],
            capture.get("timestamp_outlier_packet_count", 0),
            capture.get("timestamp_quarantined_flow_count", 0),
            capture.get("timestamp_quarantined_packet_count", 0),
            source.get("_effective_parser_backend", options.parser_backend),
            source.get("_effective_flow_mode", options.flow_mode),
            source.get("_fallback_reason") or "none",
        )
    LOG.info(
        "[RAW FLOW TOTAL] %d (mode=%s idle=%s active=%s udp=%s dedup=%s)",
        sum(counts.values()),
        options.flow_mode,
        options.idle_timeout,
        options.active_timeout,
        options.include_udp,
        options.deduplicate,
    )
    return counts


def _select_flows(raw_sources, limit: int, minimum: int, seed: int):
    """Select eligible base flows across files; limit=0 keeps every eligible flow."""
    limit = int(limit)
    if limit < 0:
        raise ValueError("samples_per_label must be nonnegative (0 means all)")
    selected: dict[int, list[tuple[Path, int, str]]] = defaultdict(list)
    counts: dict[int, int] = defaultdict(int)
    original: dict[int, int] = defaultdict(int)
    rngs = {
        label: np.random.default_rng(
            np.random.SeedSequence(
                [seed, len(CLASS_NAMES) if label == UNLABELED_ID else label]
            )
        )
        for label in (*range(len(CLASS_NAMES)), UNLABELED_ID)
    }
    for source, database in raw_sources:
        label = source["label"]
        with _read_db(database) as connection:
            total, eligible = connection.execute(
                "SELECT COUNT(*), COUNT(CASE WHEN n >= ? THEN 1 END) FROM flows",
                (minimum,),
            ).fetchone()
            original[label] += total
            # The native ID is a capture-local first packet ordinal. Never
            # group by five-tuple or merge IDs from separate databases.
            LOG.info("[PCAP FILE FLOW DISTRIBUTION] %s | label=%s | original=%d | "
                     "eligible=%d | minimum_packets=%d | parser=%s | mode=%s",
                     source["path"], label, total, eligible, minimum,
                     source.get("_effective_parser_backend", "unknown"),
                     source.get("_effective_flow_mode", "unknown"))
            if source.get("_effective_parser_backend") == "darkflow":
                causes = connection.execute(
                    "SELECT m.expire_cause, COUNT(*), "
                    "COUNT(CASE WHEN f.n >= ? THEN 1 END) "
                    "FROM native_flow_meta m JOIN flows f ON m.id=f.id "
                    "GROUP BY m.expire_cause ORDER BY m.expire_cause", (minimum,)
                ).fetchall()
                LOG.info("[PCAP NATIVE FLOW CAUSES] %s | original/eligible=%s",
                         source["path"], {cause: (n, e) for cause, n, e in causes})
            for (identity,) in connection.execute(
                "SELECT id FROM flows WHERE n >= ? ORDER BY id", (minimum,)
            ):
                counts[label] += 1
                reference = (database, identity, source["path"])
                group = selected[label]
                if limit <= 0 or len(group) < limit:
                    group.append(reference)
                else:
                    position = int(rngs[label].integers(counts[label]))
                    if position < limit:
                        group[position] = reference
    LOG.info("[PCAP FLOW DISTRIBUTION] minimum_packets=%d | original=%s | eligible=%s | retained=%s",
             minimum, dict(sorted(original.items())),
             {label: counts.get(label, 0) for label in sorted(original)},
             {label: len(selected.get(label, ())) for label in sorted(original)})
    if limit == 0:
        mismatched = {
            label: (len(selected.get(label, ())), count)
            for label, count in counts.items()
            if len(selected.get(label, ())) != count
        }
        if mismatched:
            raise RuntimeError(
                "All-Eligible selection invariant failed; retained/eligible "
                f"counts differ by class: {mismatched}"
            )
        LOG.info(
            "[FLOW SELECTION] samples_per_label=0; retained every Eligible "
            "original flow by class: %s",
            dict(sorted(counts.items())),
        )

    return {
        label: sorted(group, key=lambda x: (x[2], x[1]))
        for label, group in sorted(selected.items())
    }, dict(counts)


def _utc_date(ns: int) -> str:
    return (
        datetime.fromtimestamp(ns // 1_000_000_000, tz=timezone.utc).date().isoformat()
    )


def _dataset_statistics(
    dataset,
    records,
    raw_sources,
    selected,
    candidates,
    duplicates,
    cache_key,
    *,
    include_udp: bool = True,
    flow_mode: str = FLOW_MODE,
    parser_backend: str = "darkflow",
    fallback_backend: str = "scapy",
    skipped_pcaps=(),
):
    """Aggregate exact full-flow statistics for selected real flows, before augmentation."""
    unlabeled = all(r["label"] == UNLABELED_ID for r in records)
    class_ids = (*range(len(CLASS_NAMES)), UNLABELED_ID)
    original = {i: 0 for i in class_ids}
    eligible = {i: int(candidates.get(i, 0)) for i in class_ids}
    retained = {i: len(selected.get(i, ())) for i in class_ids}
    selected_ids = defaultdict(list)
    for references in selected.values():
        for database, identity, _ in references:
            selected_ids[database].append(identity)

    lo, hi = None, None
    packet_counts, durations_ns = [], []
    per_pcap_flows = {}
    per_pcap_timestamp_order = {}
    per_pcap_extraction = {}
    fallback_pcaps = []
    truncated_tail_pcaps = []
    effective_flow_modes = set()
    effective_parser_backends = set()
    for source, database in raw_sources:
        with _read_db(database) as connection:
            capture = json.loads(
                connection.execute("SELECT json FROM capture_stats").fetchone()[0]
            )
            original[source["label"]] += int(capture["flow_count"])
            per_pcap_flows[source["path"]] = int(capture["flow_count"])
            effective_parser = source.get(
                "_effective_parser_backend", parser_backend
            )
            effective_mode = source.get("_effective_flow_mode", flow_mode)
            fallback_reason = source.get("_fallback_reason")
            effective_parser_backends.add(effective_parser)
            effective_flow_modes.add(effective_mode)
            tail_offset = capture.get("truncated_tail_offset")
            per_pcap_extraction[source["path"]] = {
                "parser_backend": effective_parser,
                "flow_mode": effective_mode,
                "fallback_reason": fallback_reason,
                "truncated_tail_offset": tail_offset,
                "prefix_only": bool(capture.get("prefix_only") or tail_offset is not None),
                "corrupt_record_offset": capture.get("corrupt_record_offset"),
                "prefix_stop_reason": capture.get("prefix_stop_reason"),
                "complete_packet_count": int(capture.get("packet_count", 0)),
                "transport_packet_count": int(capture.get("accepted_packet_count", 0)),
                "flow_packet_count": int(capture.get("accepted_flow_packet_count", capture.get("accepted_packet_count", 0))),
                "decoded_transport_packet_count": int(capture.get("decoded_transport_packet_count", 0)),
                "decoded_flow_packet_count": int(capture.get("decoded_flow_packet_count", capture.get("accepted_packet_count", 0))),
                "accepted_flow_packet_count": int(capture.get("accepted_flow_packet_count", capture.get("accepted_packet_count", 0))),
                "protocol_packet_counts": capture.get("protocol_packet_counts", {}),
                "decoded_protocol_packet_counts": capture.get("decoded_protocol_packet_counts", capture.get("protocol_packet_counts", {})),
                "discarded_continuation_packet_count": int(capture.get("discarded_continuation_packet_count", 0)),
                "timestamp_outlier_packet_count": int(capture.get("timestamp_outlier_packet_count", 0)),
                "timestamp_excluded_transport_packet_count": int(capture.get("timestamp_excluded_transport_packet_count", 0)),
                "timestamp_excluded_flow_packet_count": int(capture.get("timestamp_excluded_flow_packet_count", capture.get("timestamp_excluded_transport_packet_count", 0))),
                "timestamp_invalid_packet_count": int(capture.get("timestamp_invalid_packet_count", 0)),
                "timestamp_quarantined_flow_count": int(capture.get("timestamp_quarantined_flow_count", 0)),
                "timestamp_quarantined_packet_count": int(capture.get("timestamp_quarantined_packet_count", 0)),
                "flow_count": int(capture["flow_count"]),
            }
            if fallback_reason:
                fallback_pcaps.append({
                    "path": source["path"],
                    "reason": fallback_reason,
                    "parser_backend": effective_parser,
                    "flow_mode": effective_mode,
                    "flow_count": int(capture["flow_count"]),
                    "packet_count": int(capture.get("packet_count", 0)),
                })
            if tail_offset is not None:
                truncated_tail_pcaps.append({
                    "path": source["path"],
                    "offset": int(tail_offset),
                    "complete_packet_count": int(capture.get("packet_count", 0)),
                    "flow_count": int(capture["flow_count"]),
                })
            per_pcap_timestamp_order[source["path"]] = {
                "regressions": int(capture.get("timestamp_regressions", 0)),
                "max_backward_ms": float(
                    capture.get("max_backward_ns", 0) / 1_000_000.0
                ),
                "capture_start": (
                    _utc_date(capture["first_ns"])
                    if capture["first_ns"] is not None
                    else None
                ),
                "capture_end": (
                    _utc_date(capture["last_ns"])
                    if capture["last_ns"] is not None
                    else None
                ),
                "truncated_tail_offset": tail_offset,
            }
            if capture["first_ns"] is not None:
                lo = capture["first_ns"] if lo is None else min(lo, capture["first_ns"])
                hi = capture["last_ns"] if hi is None else max(hi, capture["last_ns"])

            ids = selected_ids.get(database, ())
            for start in range(0, len(ids), 500):
                batch = ids[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT packet_count,duration_ns FROM flow_stats WHERE id IN ({placeholders})",
                    batch,
                ).fetchall()

                if len(rows) != len(batch):
                    raise ValueError(f"Missing selected flow statistics in {database}")
                for n, duration in rows:
                    packet_counts.append(n)
                    durations_ns.append(duration)

    if len(packet_counts) != sum(retained.values()) or any(
        not 0 <= retained[i] <= eligible[i] <= original[i] for i in original
    ):
        raise ValueError("Inconsistent dataset statistics")

    bytes_total = sum(r["size"] for r in records)
    return {
        "dataset": dataset,
        "cache_key": cache_key,
        "collection_period": None if lo is None else [_utc_date(lo), _utc_date(hi)],
        "collection_start_ns": lo,
        "collection_end_ns": hi,
        "number_of_pcap_files": len(records),
        "raw_pcap_bytes": bytes_total,
        "raw_pcap_size_gb": bytes_total / 1_000_000_000,
        "unique_pcap_files": len(raw_sources),
        "duplicate_pcap_files": len(duplicates),
        "skipped_pcap_files": len(skipped_pcaps),
        "skipped_pcaps": list(skipped_pcaps),
        "cache_role": "unlabeled" if unlabeled else "labeled",
        "include_udp": include_udp,
        "flow_mode": flow_mode,
        "parser_backend": parser_backend,
        "fallback_backend": fallback_backend,
        "effective_parser_backends": sorted(effective_parser_backends),
        "effective_flow_modes": sorted(effective_flow_modes),
        "mixed_effective_parser_backends": len(effective_parser_backends) > 1,
        "mixed_effective_flow_modes": len(effective_flow_modes) > 1,
        "per_pcap_extraction": per_pcap_extraction,
        "fallback_pcap_files": len(fallback_pcaps),
        "fallback_pcaps": fallback_pcaps,
        "truncated_tail_pcap_files": len(truncated_tail_pcaps),
        "truncated_tail_pcaps": truncated_tail_pcaps,
        "per_pcap_flows": per_pcap_flows,
        "per_pcap_timestamp_order": per_pcap_timestamp_order,
        "flow_protocols": (["TCP", "UDP"] if include_udp else ["TCP"]) + ["ICMP", "ICMPv6"],
        "transport_protocols": (["TCP", "UDP"] if include_udp else ["TCP"]) + ["ICMP", "ICMPv6"],
        "original_flows": sum(original.values()),
        "eligible_flows": sum(eligible.values()),
        "retained_flows": sum(retained.values()),
        "number_of_retained_classes": sum(
            retained[i] > 0 for i in range(len(CLASS_NAMES))
        ),
        "unlabeled_statistics": {
            "original": original[UNLABELED_ID],
            "eligible": eligible[UNLABELED_ID],
            "retained": retained[UNLABELED_ID],
        },
        "mean_packets_per_flow": mean(packet_counts) if packet_counts else None,
        "median_packets_per_flow": median(packet_counts) if packet_counts else None,
        "mean_flow_duration_s": mean(durations_ns) / 1_000_000_000
        if durations_ns
        else None,
        "median_flow_duration_s": median(durations_ns) / 1_000_000_000
        if durations_ns
        else None,
        "auxiliary_traffic_used": dataset == "sc",
        "class_distribution": {str(i): retained[i] for i in range(len(CLASS_NAMES))},
        "class_statistics": {
            str(i): {
                "class_name": name,
                "original": original[i],
                "eligible": eligible[i],
                "retained": retained[i],
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "statistics_scope": {
            "files": "input PCAPs before file deduplication (see cache_role)",
            "collection_period": "all packets in successfully parsed unique input captures; UTC",
            "original_flows": (
                "One flow per bidirectional five-tuple generation (per PCAP); "
                "after inventory/deduplication (if enabled), before length filtering"
            ),
            "retained_flows": (
                "real transport flows after length filtering and class sampling, "
                "before augmentation"
            ),
            "means": "full observed transport flows of retained real flows; not truncated prefixes",
            "medians": "full observed transport flows of retained real flows; not truncated prefixes",
            "auxiliary_traffic_used": "dataset annotation supplied by user, not inferred",
        },
    }


def _load_sequence_and_protocol(
    database: Path, identity: int
) -> tuple[np.ndarray, int]:
    with _read_db(database) as connection:
        row = connection.execute(
            "SELECT f.n, f.x, s.protocol "
            "FROM flows AS f JOIN flow_stats AS s ON s.id=f.id WHERE f.id=?",
            (identity,),
        ).fetchone()
    if row is None or len(row[1]) != LEN_FEATURES * row[0] * 8:
        raise ValueError(
            f"Invalid raw flow cache {database}, id={identity}; remove this DB and retry"
        )
    sequence = np.frombuffer(row[1], dtype="<f8").reshape(LEN_FEATURES, row[0]).copy()
    return sequence, int(row[2])


def _load_sequence(database: Path, identity: int) -> np.ndarray:
    """Backward-compatible sequence-only accessor."""
    return _load_sequence_and_protocol(database, identity)[0]


def _load_tcp_headers(database: Path, identity: int) -> np.ndarray:
    """Read auxiliary packet header sizes, never exposed as model features."""
    with _read_db(database) as connection:
        row = connection.execute(
            "SELECT n, tcp_headers FROM flows WHERE id=?", (identity,)
        ).fetchone()
    if row is None or len(row[1]) != row[0]:
        raise ValueError(f"Invalid TCP header metadata: {database}, id={identity}")
    return np.frombuffer(row[1], dtype=np.uint8).copy()


def _fit(sequence: np.ndarray, length: int) -> np.ndarray:
    output = np.zeros((LEN_FEATURES, length), dtype=np.float64)
    n = min(length, sequence.shape[1])
    output[:, :n] = sequence[:, :n]
    return output


def _sequence_for_view(sequence: np.ndarray) -> np.ndarray:
    """Derived chronological view; retain exact capture-order raw cache."""
    return chronological_sequence(sequence)[0]


def _normalize_features(sequence: np.ndarray) -> np.ndarray:
    """Normalize raw packets and encode direction into all three model rows.

    The first three rows become the HyperTor/MAML/ProtoNet model input:

    0. direction * log-normalized packet length;
    1. direction * log-normalized elapsed time from the first packet;
    2. direction * log-normalized inter-arrival time.

    Packets are put in stable chronological order and elapsed time is rebased
    to zero before deriving IAT. IAT is differenced before applying direction,
    so a direction change never changes the measured time gap. Padding stays
    zero. All scales are fixed physical references (not train/test-fitted),
    and log1p deliberately does not clip values above the reference scales.
    """
    # Difference cumulative timestamps in float64 before casting to model
    # precision; float32 cannot resolve microsecond gaps after long elapsed time.
    x = np.array(sequence, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[0] != LEN_FEATURES:
        raise ValueError("Expected transport sequence with shape (15, T)")
    x = _sequence_for_view(x)
    present = x[0] != 0
    direction = x[0, present]
    packet_length = x[1, present]
    elapsed_us = x[2, present]
    if not np.isin(direction, (-1.0, 1.0)).all():
        raise ValueError("Present packets must have direction +1 or -1")
    if np.any(packet_length < 0) or np.any(elapsed_us < 0):
        raise ValueError("Packet lengths and rebased timestamps must be nonnegative")

    # Compute chronological IAT in float64 before modifying the timestamp row
    # or multiplying any channel by direction.
    iat_us = packet_iat_us(elapsed_us)

    length_denominator = np.log1p(NORMALIZATION["packet_length_reference_bytes"])
    elapsed_denominator = np.log1p(NORMALIZATION["relative_time_reference_us"])
    iat_denominator = np.log1p(NORMALIZATION["iat_reference_us"])
    x[0] = 0.0
    x[1] = 0.0
    x[2] = 0.0
    if present.any():
        x[0, present] = direction * (np.log1p(packet_length) / length_denominator)
        x[1, present] = direction * (np.log1p(elapsed_us) / elapsed_denominator)
        x[2, present] = direction * (np.log1p(iat_us) / iat_denominator)

    x[3] /= NORMALIZATION["tcp_window_bytes"]
    x[12] /= NORMALIZATION["ttl"]
    return x.astype(np.float32, copy=False)


@contextlib.contextmanager
def _isolated_seed(seed: int):
    # The simulator uses random and `np.random` globally. Restore both so
    # cache misses do not change the training RNG stream relative to cache hits.
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def _build_arrays(selected, augmentation, simulator_class, *, view_index=0):
    """Build one training view per original Flow, optionally replacing it.

    ``simulation_samples_perclass`` is a class-level budget across the whole
    seed range, not a per-seed multiplier. A zero/negative budget means all
    eligible TCP source Flows in the outer Train pool. Each call creates one
    deterministic augmented view, selected by ``view_index``. Repeated calls
    with different indices retain the same selected source Flows but use
    independent simulator RNG streams. Replacing the clean row (rather than
    appending another row) preserves the original Flow sampling weight; callers
    that need multiple views attach them to the same source-Flow identity.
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
    simulator = (
        simulator_class(dataclasses.replace(augmentation, seed=None))
        if enabled
        else None
    )
    arrays, provenance, counts = {}, {}, {}
    for label, references in selected.items():
        loaded = [
            _load_sequence_and_protocol(db, identity) for db, identity, _ in references
        ]
        sequences = [sequence for sequence, _ in loaded]
        protocols = [protocol for _, protocol in loaded]
        # Include the full resolved capture path: equal PCAP basenames in
        # different subdirectories must never collapse into one source Flow.
        base_ids = [f"{db.resolve()}:{identity}" for db, identity, _ in references]
        samples = [
            _normalize_features(_fit(_sequence_for_view(sequence), augmentation.target_seq_len))
            for sequence in sequences
        ]
        sources = [source for _, _, source in references]
        origins = list(base_ids)
        seeds = [-1] * len(samples)
        sample_protocols = list(protocols)
        augmented_indices: list[int] = []

        if enabled:
            # The simulator models TCP behavior (Nagle/RTO/retransmission).
            # Keep UDP samples as observed; only augment selected TCP flows.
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
                    _digest(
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

                # The inclusive seed range is a pool of deterministic simulator
                # seeds. Pick exactly one seed per selected source Flow. Do not
                # create one copy per seed: that was the source of the 27x
                # oversampling seen with (2000, 2026).
                seed_count = last - first + 1
                for index in selected_tcp.tolist():
                    seed_token = int(
                        _digest([base_ids[index], int(label), "tcp-view-seed-v3"])[:8],
                        16,
                    )
                    seed = first + (seed_token % seed_count)
                    # Keep the source-Flow selection fixed across views while
                    # deriving independent deterministic simulator randomness.
                    # The default view (0) retains the historical seed exactly.
                    seed_material = [seed, augmentation.seed, base_ids[index]]
                    if view_index:
                        seed_material.append(view_index)
                    derived = int(_digest(seed_material)[:8], 16)
                    with _isolated_seed(derived):
                        kwargs = {}
                        if augmentation.simulate_nagle:
                            db, identity, _ = references[index]
                            kwargs["tcp_header_bytes"] = _load_tcp_headers(db, identity)
                        sample = simulator.augment_tcp_sequence(sequences[index], **kwargs)

                    if (
                        sample.shape != (LEN_FEATURES, augmentation.target_seq_len)
                        or not np.isfinite(sample).all()
                    ):
                        raise ValueError("TCP simulator returned invalid features")

                    # One row remains one original Flow. The clean view is
                    # replaced, not duplicated, so sampling weights stay equal.
                    samples[index] = _normalize_features(sample)
                    seeds[index] = seed
                    augmented_indices.append(index)

        arrays[label] = np.stack(samples, axis=0)[:, None, :, :]
        provenance[f"base_id_{label}"] = np.asarray(origins)
        provenance[f"source_{label}"] = np.asarray(sources)
        provenance[f"seed_{label}"] = np.asarray(seeds, dtype=np.int64)
        provenance[f"protocol_{label}"] = np.asarray(sample_protocols, dtype=np.uint8)
        counts[str(label)] = {
            "base": len(sequences),
            "augmented": len(augmented_indices),
            "unique_augmented_sources": len(augmented_indices),
            "total_rows": len(samples),
        }

    return arrays, provenance, counts


def _save_view(path: Path, arrays, provenance, metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(
                stream,
                metadata=np.asarray(_json(metadata)),
                **{f"class_{k}": value for k, value in arrays.items()},
                **provenance,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

    _atomic_json(path.with_suffix(".json"), metadata)
    _atomic_json(path.with_suffix(".stats.json"), metadata["statistics"])


def _load_view(path: Path, identity: str, target: int, *, unlabeled: bool = False):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata["cache_key"] != identity:
                raise ValueError("cache key mismatch")
            if metadata["statistics"]["cache_key"] != identity:
                raise ValueError("statistics cache key mismatch")

            arrays = {
                int(key[6:]): stored[key]
                for key in stored.files
                if key.startswith("class_")
            }
            if not arrays:
                raise ValueError("empty class cache")
            if unlabeled and set(arrays) != {UNLABELED_ID}:
                raise ValueError("expected only the unlabeled pool")
            if metadata["statistics"].get("cache_role") != (
                "unlabeled" if unlabeled else "labeled"
            ):
                raise ValueError("cache role mismatch")
            allowed = {UNLABELED_ID} if unlabeled else set(range(len(CLASS_NAMES)))
            for label, array in arrays.items():
                if (
                    label not in allowed
                    or array.ndim != 4
                    or array.shape[1:]
                    != (1, len(HYPERTOR_FEATURE_NAMES), target)
                ):
                    raise ValueError("cache tensor shape mismatch")
                if (
                    array.shape[0] == 0
                    or array.dtype != np.float32
                    or not np.isfinite(array).all()
                ):
                    raise ValueError("invalid cache values")

        stats_path = path.with_suffix(".stats.json")
        if not stats_path.is_file():
            _atomic_json(stats_path, metadata["statistics"])
        tex_path = path.with_suffix(".stats.tex")
        if not unlabeled and not tex_path.is_file():
            stats = metadata["statistics"]
            write_dataset_tables({stats["dataset"]: stats}, tex_path)
        LOG.info("[VIEW HIT] %s; statistics=%s", path, stats_path)
        for error in metadata["statistics"].get("skipped_pcaps", ()):
            _log_skipped_pcap(error)
        for fallback in metadata["statistics"].get("fallback_pcaps", ()):
            _log_fallback_pcap(fallback)
        for tail in metadata["statistics"].get("truncated_tail_pcaps", ()):
            LOG.warning(
                "[PCAP TRUNCATED TAIL RECOVERED] %s | offset=%d | "
                "retained_complete_packets=%d",
                tail["path"],
                tail["offset"],
                tail["complete_packet_count"],
            )

        return arrays
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        LOG.warning("[VIEW INVALID] %s: %s; rebuilding", path, exc)
        return None


def split_flow_references(selected, fraction, seed, min_test_flows=0):
    """Class-stratified split with a minimal Train-to-Test capacity transfer."""
    if not 0 < fraction < 1 or seed < 0:
        raise ValueError("Require 0 < pcap_train_fraction < 1 and nonnegative seed")
    from hypertor.core.episode_capacity import rebalance_split_counts

    train, test, details = {}, {}, {}
    for label, refs in sorted(selected.items()):
        if len(refs) < 2:
            raise ValueError(
                f"Class {label}: need at least two original flows to split"
            )
        n_train, n_test, moved = rebalance_split_counts(
            len(refs), fraction, min_test_flows, label=label
        )
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [seed, len(CLASS_NAMES) if label == UNLABELED_ID else label]
            )
        )
        order = rng.permutation(len(refs))
        train[label] = [refs[int(i)] for i in np.sort(order[:n_train])]
        test[label] = [refs[int(i)] for i in np.sort(order[n_train:])]
        details[str(label)] = {
            "total_flows": int(len(refs)),
            "requested_train_flows": int(n_train + moved),
            "requested_test_flows": int(n_test - moved),
            "train_flows": int(n_train),
            "test_flows": int(n_test),
            "moved_train_to_test": int(moved),
            "minimum_test_flows": int(min_test_flows),
        }

    return train, test, details


def load_pcap_dataset(
    data_config,
    flows_shape: tuple[int, int],
    *,
    return_flow_ids=False,
    return_population_counts=False,
    augmentation_view_index=0,
):
    """Cache-first entry point. Source files must still exist for identity checks.

    Changing augmentation/seed/sample count reuses raw caches. Raw caches are
    invalidated only by source identity, parser-relevant settings, or an explicit
    RAW_CACHE_VERSION bump; view caches use effective output-affecting settings,
    including ``augmentation_view_index``.
    With pcap_train_fraction > 0, split selected original references before
    augmentation; held-out test is always unaugmented. With zero, preserve the
    legacy single-pool behavior. Dataset overview counts describe the full
    selected population; split_statistics describes this particular view.
    """
    from hypertor.aug.tcp import tor

    if (
        isinstance(augmentation_view_index, bool)
        or not isinstance(augmentation_view_index, (int, np.integer))
        or augmentation_view_index < 0
    ):
        raise ValueError("augmentation_view_index must be a nonnegative integer")
    augmentation_view_index = int(augmentation_view_index)
    options = PcapOptions(**(getattr(data_config, "pcap_options", None) or {}))
    if int(data_config.num_samples_per_label) < 0:
        raise ValueError("num_samples_per_label must be nonnegative (0 means all)")
    augmentation = data_config.tcp_aug_config
    fraction = getattr(data_config, "pcap_train_fraction", 0.0)
    split_seed = getattr(data_config, "pcap_split_seed", 2026)
    split = data_config.ds_split if fraction else "all"
    if fraction and (
        not 0 < fraction < 1 or split not in {"train", "test"} or split_seed < 0
    ):
        raise ValueError("Invalid PCAP train/test split configuration")
    if augmentation is not None and split == "test":
        augmentation = dataclasses.replace(
            augmentation,
            simulate_nagle=False,
            simulate_packet_shift=False,
            simulate_packet_loss=False,
            simulate_packet_duplication=False,
        )
    if augmentation is None:
        raise ValueError("tcp_aug_config is required for direct PCAP loading")
    if options.unlabeled and (
        data_config.num_samples_per_label != 0
        or getattr(data_config, "shuffle_labels_seed", 0) != 0
        or any(
            getattr(augmentation, flag)
            for flag in (
                "simulate_nagle",
                "simulate_packet_shift",
                "simulate_packet_loss",
                "simulate_packet_duplication",
            )
        )
    ):
        raise ValueError("Use `load_unlabeled_pcap_dataset` for auxiliary traffic")
    if augmentation.num_newold_flows != 1:
        raise ValueError("Direct PCAP adapter currently requires --newold_flows=1")

    target = augmentation.target_seq_len
    if target <= 0 or options.packet_limit < target or augmentation.drop_seq_len < 1:
        raise ValueError(
            "Require target_seq_len > 0, packet_limit >= target_seq_len, drop_seq_len >= 1"
        )
    if augmentation.drop_seq_len > options.packet_limit:
        raise ValueError("drop_seq_len must not exceed pcap_packet_limit")
    if augmentation.simulate_nagle and (
        augmentation.max_rtt <= 0 or augmentation.mss <= 0
    ):
        raise ValueError("The existing Nagle simulator requires max_rtt>0 and mss>0")
    if not 0 <= augmentation.max_rate < 1:
        raise ValueError("Require 0 <= TCP max_rate < 1")
    if (
        augmentation.scale <= 0
        or augmentation.loc < 0
        or augmentation.anomaly_delay < 0
    ):
        raise ValueError(
            "TCP delay parameters must be nonnegative; scale must be positive"
        )

    seed_range = augmentation.simulation_seeds
    if len(seed_range) != 2 or not 0 <= int(seed_range[0]) <= int(seed_range[1]):
        raise ValueError(
            "simulation_seeds must be two nonnegative endpoints, e.g. 2000,2026 (inclusive)"
        )
    if (
        options.fingerprint not in {"stat", "sha256"}
        or not np.isfinite(options.idle_timeout)
        or options.idle_timeout < 0
        or options.parser_backend not in PARSER_BACKENDS
        or options.fallback_backend not in FALLBACK_BACKENDS
        or options.sampling_seed < 0
        or not isinstance(options.include_udp, bool)
    ):
        raise ValueError(
            "Invalid PCAP fingerprint/timeout/backend/fallback/sampling_seed/include_udp option"
        )

    _validate_pcap_options(options)

    height, width = map(int, flows_shape)
    if height != len(HYPERTOR_FEATURE_NAMES) or width != target:
        raise ValueError(
            f"HyperTor uses exactly {len(HYPERTOR_FEATURE_NAMES)} input features "
            f"{HYPERTOR_FEATURE_NAMES}; use --flows_shape=3,{target}. "
            "The remaining raw fields are retained only for method-specific baselines."
        )
    root = Path(data_config.pcap_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"PCAP directory does not exist: {root}")
    if not data_config.cache_path:
        raise ValueError("--data_numpy_dir must specify a writable cache directory")
    dataset = _DATASETS.get(data_config.dataset_name.lower())
    if dataset is None:
        raise ValueError(f"Unsupported direct-PCAP dataset: {data_config.dataset_name}")

    cache = Path(data_config.cache_path).expanduser().resolve() / "pcap" / dataset
    inventory_started = time.perf_counter()
    LOG.info(
        "[PCAP INVENTORY] Scanning %s (recursive=%s)",
        root,
        options.recursive,
    )
    records = _inventory(root, options)
    LOG.info(
        "[PCAP INVENTORY] Found %d labeled PCAP files in %.1fs",
        len(records),
        time.perf_counter() - inventory_started,
    )

    signature = {
        "schema": SCHEMA,
        "view_cache_version": VIEW_CACHE_VERSION,
        "dataset": dataset,
        "root": str(root),
        # Inventory already contains the effective relative paths, inferred or
        # overridden labels, file sizes/mtimes, and an optional input-PCAP SHA256.
        "sources": records,
        "classes": CLASS_NAMES,
        "features": FEATURE_NAMES,
        "model_input_features": HYPERTOR_FEATURE_NAMES,
        "normalization": dict(NORMALIZATION),
        # Parsing options are represented separately from selection/view options.
        "raw_cache": {
            "version": RAW_CACHE_VERSION,
            "parser_options": _raw_parse_options(options),
        },
        "fallback_backend": options.fallback_backend,
        "inventory_options": {
            "deduplicate": bool(options.deduplicate),
            "sampling_seed": int(options.sampling_seed),
            "unlabeled": bool(options.unlabeled),
        },
        "tcp_augmentation": _effective_augmentation_config(augmentation),
        "augmentation_view_index": augmentation_view_index,
        "num_samples_per_label": int(data_config.num_samples_per_label),
        "split": split,
        "train_fraction": fraction,
        "split_seed": split_seed,
        "minimum_test_flows": int(getattr(data_config, "pcap_min_test_flows", 0)),
    }
    identity = _digest(signature)
    view_path = cache / "views" / (identity + ".npz")
    # Log the effective view cache identity on every invocation, independently
    # of whether the NPZ is served from cache or rebuilt below.
    LOG.info(
        "[PCAP VIEW HASH] hash=%s | dataset=%s | split=%s | "
        "augmentation_view_index=%d | path=%s",
        identity,
        dataset,
        split,
        augmentation_view_index,
        view_path,
    )
    output = _load_view(view_path, identity, target, unlabeled=options.unlabeled)
    if output is None:
        LOG.info("[PCAP VIEW] Cache miss: %s", view_path)
    else:
        LOG.info("[PCAP VIEW] Cache hit: %s", view_path)
    if output is None:
        with _build_lock(cache / ".build.lock"):
            output = _load_view(
                view_path, identity, target, unlabeled=options.unlabeled
            )
            if output is None:
                LOG.info("[VIEW MISS] %s", view_path)
                unique, duplicates = _deduplicate(
                    root, records, cache, options.deduplicate
                )
                raw_sources, skipped_pcaps = _collect_raw_sources(
                    root, unique, cache, options
                )
                selected, candidates = _select_flows(
                    raw_sources,
                    data_config.num_samples_per_label,
                    augmentation.drop_seq_len,
                    options.sampling_seed,
                )
                if not selected:
                    raise ValueError(
                        "No transport flow satisfies drop_seq_len; check capture "
                        "protocol, UDP option, and labels"
                    )

                statistics = _dataset_statistics(
                    dataset,
                    records,
                    raw_sources,
                    selected,
                    candidates,
                    duplicates,
                    identity,
                    include_udp=options.include_udp,
                    parser_backend=options.parser_backend,
                    fallback_backend=options.fallback_backend,
                    skipped_pcaps=skipped_pcaps,
                )
                split_selected = selected
                if fraction:
                    min_test_flows = int(getattr(data_config, "pcap_min_test_flows", 0))
                    train_refs, test_refs, split_details = split_flow_references(
                        selected, fraction, split_seed, min_test_flows
                    )
                    split_selected = train_refs if split == "train" else test_refs
                    statistics["split_statistics"] = {
                        "split": split,
                        "train_fraction": fraction,
                        "split_seed": split_seed,
                        "minimum_test_flows": min_test_flows,
                        "per_class": split_details,
                        "class_counts": {
                            str(label): len(refs)
                            for label, refs in split_selected.items()
                        },
                        "base_flows": sum(map(len, split_selected.values())),
                    }
                # Publish extraction statistics before augmentation begins
                if _inventory(root, options) != records:
                    raise RuntimeError(
                        "Source inventory changed during statistics collection"
                    )
                _atomic_json(view_path.with_suffix(".stats.json"), statistics)
                if not options.unlabeled:
                    write_dataset_tables(
                        {dataset: statistics}, view_path.with_suffix(".stats.tex")
                    )

                LOG.info("[DATASET STATS] %s", view_path.with_suffix(".stats.json"))
                LOG.info(
                    "[DATASET STATS] %s: original=%d eligible=%d retained=%d classes=%d",
                    dataset,
                    statistics["original_flows"],
                    statistics["eligible_flows"],
                    statistics["retained_flows"],
                    statistics["number_of_retained_classes"],
                )

                output, provenance, counts = _build_arrays(
                    split_selected,
                    augmentation,
                    tor.TCPSequenceSimulator,
                    view_index=augmentation_view_index,
                )
                # The shared raw-flow cache and simulator retain all 15 fields;
                # the model view stores signed log-length, elapsed time and IAT.
                output = {
                    label: select_hypertor_feature_axis(array, axis=2)
                    for label, array in output.items()
                }
                if _inventory(root, options) != records:
                    raise RuntimeError(
                        "Source inventory changed during cache build; run again"
                    )

                metadata = {
                    "cache_key": identity,
                    "signature": signature,
                    "counts": counts,
                    "statistics": statistics,
                    "candidate_flows": candidates,
                    "duplicates": duplicates,
                    "skipped_pcaps": skipped_pcaps,
                    "available_labels": sorted(output),
                    "class_names": CLASS_NAMES,
                    "unlabeled_id": UNLABELED_ID if options.unlabeled else None,
                }
                _save_view(view_path, output, provenance, metadata)
                LOG.info("[VIEW SAVE] %s; class counts=%s", view_path, counts)

    LOG.info(
        "[PCAP CLASSES] %s",
        {
            label: "Unlabeled" if label == UNLABELED_ID else CLASS_NAMES[label]
            for label in sorted(output)
        },
    )
    flow_ids = population_counts = None
    if return_flow_ids or return_population_counts:
        with np.load(view_path, allow_pickle=False) as stored:
            if return_flow_ids:
                flow_ids = {label: stored[f"base_id_{label}"] for label in output}
            if return_population_counts:
                stats = json.loads(str(stored["metadata"].item()))["statistics"]
                if options.unlabeled:
                    population_counts = {
                        UNLABELED_ID: int(stats["unlabeled_statistics"]["retained"])
                    }
                else:
                    population_counts = {
                        label: int(stats["class_distribution"][str(label)])
                        for label in output
                    }
    if return_flow_ids:
        for label, ids in flow_ids.items():
            if len(ids) != len(output[label]) or len(set(ids.tolist())) != len(ids):
                raise RuntimeError(f"Invalid original Flow IDs for class {label}")

    # _load_view validates that only the three named HyperTor features are cached.
    output = {label: array for label, array in sorted(output.items())}
    seed = getattr(data_config, "shuffle_labels_seed", 0)
    if seed > 0:
        keys = sorted(output)
        order = list(keys)
        random.Random(seed).shuffle(order)
        LOG.warning(
            "[LABEL SHUFFLE] returned ID -> original class: %s",
            {k: CLASS_NAMES[v] for k, v in zip(keys, order)},
        )
        output = {key: output[original] for key, original in zip(keys, order)}
        if flow_ids is not None:
            flow_ids = {key: flow_ids[original] for key, original in zip(keys, order)}

        if population_counts is not None:
            population_counts = {
                key: population_counts[original] for key, original in zip(keys, order)
            }

    if return_population_counts:
        return (
            (output, flow_ids, population_counts)
            if return_flow_ids
            else (output, population_counts)
        )
    return (output, flow_ids) if return_flow_ids else output


def load_unlabeled_pcap_dataset(
    data_config, path, flows_shape, *, label_map=""
) -> np.ndarray:
    """Shared cache entry point for offline preprocessing and training context."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Unlabeled PCAP directory does not exist: {root}")
    if (
        data_config.pcap_path
        and root == Path(data_config.pcap_path).expanduser().resolve()
    ):
        raise ValueError("Labeled and unlabeled PCAP directories must be different")
    if data_config.dataset_name.lower() not in {"sc", "self-built"}:
        raise ValueError("Auxiliary PCAP loading is configured only for SC")
    if data_config.tcp_aug_config is None:
        raise ValueError("Unlabeled auxiliary PCAP context requires tcp_aug_config")

    aug = dataclasses.replace(
        data_config.tcp_aug_config,
        simulate_nagle=False,
        simulate_packet_shift=False,
        simulate_packet_loss=False,
        simulate_packet_duplication=False,
    )
    options = dict(data_config.pcap_options or {})
    options.update(unlabeled=True, label_map=label_map)
    cfg = dataclasses.replace(
        data_config,
        pcap_path=str(root),
        pcap_options=options,
        tcp_aug_config=aug,
        num_samples_per_label=0,
        shuffle_labels_seed=0,
        num_unlabeled_per_class=0,
        use_label_subset=None,
    )

    grouped = load_pcap_dataset(cfg, tuple(flows_shape))
    if set(grouped) != {UNLABELED_ID}:
        raise ValueError(f"Expected only unlabeled flows: {root}")
    pool = grouped[UNLABELED_ID]
    if pool.ndim != 4 or pool.shape[1:] != (1, *tuple(flows_shape)) or not len(pool):
        raise ValueError(f"Invalid auxiliary pool shape: {pool.shape}")
    LOG.info("[UNLABELED] Loaded %d context flows from %s", len(pool), root)

    return pool


def validate_episode(data_config, model_config, data) -> None:
    """Readable errors for unavailable labels and per-class episode capacity."""
    if UNLABELED_ID in data:
        raise ValueError("Unlabeled flows must not enter the labeled episode pool")
    labels = data_config.use_label_subset
    if callable(labels):
        return  # Do not invoke a stateful label generator twice.

    labels = list(data) if labels is None else list(labels)
    missing = sorted(set(labels) - set(data))
    if missing:
        raise ValueError(
            f"Requested labels {missing} are absent; available labels={sorted(data)}. "
            "SafeSurf listing has no P2P (label 4); use 0-3,5-7, not 0-7."
        )
    if len(set(labels)) != len(labels) or len(labels) < model_config.num_labels:
        raise ValueError(
            "Episode labels must be unique, and num_labels must not exceed the selected class count"
        )

    support_map = getattr(data_config, "pcap_support_per_class", None)
    query_map = getattr(data_config, "pcap_query_per_class", None)
    if support_map is not None or query_map is not None:
        if support_map is None or query_map is None:
            raise ValueError("Adaptive PCAP episodes need both per-class Support and Query maps")
        small = {}
        for label in labels:
            support = int(support_map.get(label, support_map.get(str(label), 0)))
            query = int(query_map.get(label, query_map.get(str(label), 0)))
            if support < 1 or query < 1:
                raise ValueError(
                    f"class {label}: adaptive Support/Query counts must both be positive"
                )
            required = support + query
            if len(data[label]) < required:
                small[label] = {"available": len(data[label]), "required": required}
        if small:
            raise ValueError(
                f"Per-class PCAP episode pools are too small: {small}; "
                "Support/Query overlap and replacement are disabled."
            )
        return

    sizes = [model_config.num_transformer_samples, model_config.num_cnn_samples]
    if not data_config.balanced_batches or getattr(data_config, "pcap_train_fraction", 0):
        sizes = [sum(sizes)]
    required = max(
        (size + model_config.num_labels - 1) // model_config.num_labels
        for size in sizes
    )
    small = {label: len(data[label]) for label in labels if len(data[label]) < required}
    if small:
        raise ValueError(
            f"Each selected class needs at least {required} samples; insufficient classes: {small}"
        )


def write_dataset_tables(reports: dict[str, dict[str, Any]], output: Path) -> None:
    if any(report.get("cache_role") == "unlabeled" for report in reports.values()):
        raise ValueError(
            "Auxiliary statistics cannot be used in labeled dataset tables"
        )
    datasets = ("cicdarknet", "tcub", "safesurf2025", "sc")
    headers = (
        r"\textsc{CICDarknet} & \textsc{Tcub} & \textsc{SafeSurf2025} & \textsc{Sc}"
    )

    def fmt(value, kind="int"):
        if value is None:
            return "--"
        if kind == "period":
            return "--".join(value) if value[0] != value[1] else value[0]
        if kind == "bool":
            return "Yes" if value else "No"
        if kind == "gb":
            return f"{value:.3f}"
        if kind == "duration":
            return f"{value:.6g}"
        if kind == "median":
            return f"{value:g}"
        return f"{value:,}"

    def row(label, field, kind="int"):
        return (
            label
            + " & "
            + " & ".join(fmt(reports.get(d, {}).get(field), kind) for d in datasets)
            + r" \\"
        )

    overview = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{Characteristics and statistics of the four datasets before and after preprocessing}",
        r"\label{tab:dataset_overview}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        "Characteristic & " + headers + r" \\",
        r"\midrule",
        row("Collection period (UTC)", "collection_period", "period"),
        row("Number of labeled PCAP files", "number_of_pcap_files"),
        row("Raw labeled PCAP size (GB)", "raw_pcap_size_gb", "gb"),
        row("Duplicate PCAP files removed", "duplicate_pcap_files"),
        row("Extracted transport flows", "original_flows"),
        row("Eligible transport flows", "eligible_flows"),
        row("Retained transport flows", "retained_flows"),
        row("Number of retained classes", "number_of_retained_classes"),
        r"\midrule",
        row("Mean packets per retained flow", "mean_packets_per_flow", "median"),
        row("Median packets per retained flow", "median_packets_per_flow", "median"),
        row("Mean retained flow duration (s)", "mean_flow_duration_s", "duration"),
        row("Median retained flow duration (s)", "median_flow_duration_s", "duration"),
        row("UDP flows included", "include_udp", "bool"),
        row("Auxiliary traffic used", "auxiliary_traffic_used", "bool"),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    names = (
        "Browsing",
        "Chat",
        "Email",
        "File Transfer",
        "P2P",
        "Audio-Streaming",
        "Video-Streaming",
        "VoIP",
    )

    def class_count(dataset, class_id, stage):
        report = reports.get(dataset, {})
        value = report.get("class_statistics", {}).get(str(class_id), {}).get(stage)
        # Older reports may only have the retained class distribution.
        # Never substitute retained counts for unknown original/eligible counts.
        if value is None and stage == "retained":
            value = report.get("class_distribution", {}).get(str(class_id))
        return value

    def class_table(stage, caption, label):
        classes = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\scriptsize",
            r"\caption{" + caption + "}",
            r"\label{" + label + "}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            "Class & " + headers + r" \\",
            r"\midrule",
        ]
        for i, name in enumerate(names):
            classes.append(
                name
                + " & "
                + " & ".join(fmt(class_count(d, i, stage)) for d in datasets)
                + r" \\"
            )
        classes += [
            r"\midrule",
            row("Total", stage + "_flows"),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
        return classes

    tables = [overview]
    for stage, caption, label in (
        (
            "original",
            "Class-wise distribution of original labeled transport flows before length filtering",
            "tab:class_distribution_original",
        ),
        (
            "eligible",
            "Class-wise distribution of eligible labeled transport flows after length filtering "
            "and before class sampling",
            "tab:class_distribution_eligible",
        ),
        (
            "retained",
            "Class-wise distribution of retained labeled transport flows before data augmentation",
            "tab:class_distribution",
        ),
    ):
        tables.append(class_table(stage, caption, label))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n\n".join("\n".join(table) for table in tables) + "\n", encoding="utf-8"
    )


def _report_cli():
    """
    python pcap_cache.py \
        --report \
            /path/to/cicdarknet/views/xxx.stats.json \
            /path/to/tcub/views/xxx.stats.json \
            /path/to/safesurf2025/views/xxx.stats.json \
            /path/to/sc/views/xxx.stats.json \
        --tex_output dataset_tables.tex
    """
    parser = argparse.ArgumentParser(
        description="Combine already collected extraction statistics into `LaTeX` tables."
    )
    parser.add_argument(
        "--report",
        type=Path,
        nargs="+",
        required=True,
        help="Explicit `.stats.json` paths (one per dataset; avoid mixing experiment configurations).",
    )
    parser.add_argument("--tex_output", type=Path, default=Path("dataset_tables.tex"))
    args = parser.parse_args()

    reports = {}
    for path in args.report:
        report = json.loads(path.read_text(encoding="utf-8"))
        dataset = report["dataset"]
        if dataset not in set(_DATASETS.values()) or dataset in reports:
            parser.error(f"Unknown or repeated dataset: {dataset}")
        reports[dataset] = report

    write_dataset_tables(reports, args.tex_output)
    print(args.tex_output)


if __name__ == "__main__":
    _report_cli()
