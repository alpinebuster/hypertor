"""PCAP -> raw TCP-prefix cache -> configuration-specific augmented `NumPy` cache.

Training output: {global_label: float32[N, 1, H, T]}.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import random
import re
import sqlite3
import tempfile
from collections import OrderedDict, defaultdict
from typing import Any, Iterator
import zipfile

import numpy as np

LOG = logging.getLogger(__name__)
SCHEMA = "hypertor-pcap"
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
    "safesurf2025": "safesurf2025",
    "tcub": "tcub",
    "sc": "sc",
    "self-built": "sc",
}


@dataclasses.dataclass(frozen=True)
class PcapOptions:
    recursive: bool = False
    packet_limit: int = 256
    idle_timeout: float = 120.0
    label_map: str = ""
    strict_labels: bool = True
    deduplicate: bool = True
    fingerprint: str = "stat"  # "sha256" re-reads source bytes on every invocation.
    sampling_seed: int = 2026


@dataclasses.dataclass(frozen=True)
class PacketRecord:
    time_ns: int
    version: int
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


@dataclasses.dataclass
class _Flow:
    identity: int
    origin: tuple[str, int]
    first_ns: int
    last_ns: int
    syn_sequence: int | None
    rows: list[list[float]] | None = dataclasses.field(default_factory=list)
    fin_directions: set[int] = dataclasses.field(default_factory=set)
    reset: bool = False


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
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    # Class-folder layouts are optional; ignore the dataset root itself.
    for part in reversed(path.parts[:-1]):
        normalized = re.sub(r"[^a-z0-9]", "", part.lower())
        if normalized in _ALIASES:
            return _ALIASES[normalized]
    raise ValueError(f"No reliable label for {relative!r}; add it to --pcap_label_map")


def _inventory(root: Path, options: PcapOptions) -> list[dict[str, Any]]:
    overrides: dict[str, Any] = {}
    if options.label_map:
        with Path(options.label_map).expanduser().open(encoding="utf-8") as stream:
            overrides = json.load(stream)
        if not isinstance(overrides, dict):
            raise ValueError(
                "pcap_label_map must contain a JSON object: relative_path -> label/null"
            )
    candidates = root.rglob("*") if options.recursive else root.iterdir()
    records = []
    for path in sorted(candidates):
        if not path.is_file() or path.suffix.lower() not in {".pcap", ".pcapng"}:
            continue
        relative = path.relative_to(root).as_posix()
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
            f"No labelled .pcap/.pcapng files in {root}; recursive={options.recursive}"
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


def _iter_packet_records(path: Path) -> Iterator[PacketRecord]:
    # `scapy.all` registers Ethernet and common link-layer decoders for PcapReader.
    from scapy.all import IP, IPv6, TCP, PcapReader
    from scapy.layers.inet6 import IPv6ExtHdrFragment

    with PcapReader(str(path)) as packets:
        for packet in packets:
            if TCP not in packet:
                continue
            tcp = packet[TCP]
            # Associate TCP with its nearest enclosing IP, not an outer tunnel IP.
            ip = tcp.underlayer
            while ip is not None and not isinstance(ip, (IP, IPv6)):
                ip = ip.underlayer
            if ip is None:
                continue
            ipv4 = isinstance(ip, IP)
            if ipv4 and int(ip.frag) != 0:
                continue
            if (
                not ipv4
                and IPv6ExtHdrFragment in ip
                and int(ip[IPv6ExtHdrFragment].offset) != 0
            ):
                continue
            ipflags = int(ip.flags) if ipv4 else 0
            yield PacketRecord(
                time_ns=int(packet.time * 1_000_000_000),
                version=4 if ipv4 else 6,
                src=str(ip.src),
                dst=str(ip.dst),
                sport=int(tcp.sport),
                dport=int(tcp.dport),
                length=len(packet),
                flags=int(tcp.flags),
                sequence=int(tcp.seq),
                window=int(tcp.window),
                ttl=int(ip.ttl if ipv4 else ip.hlim),
                df=int(bool(ipflags & 2)),
                mf=int(bool(ipflags & 1)),
            )


def _extract_to_sqlite(
    path: Path, output: Path, options: PcapOptions, identity: dict[str, Any]
) -> None:
    """Stream decoded packets; persist each flow prefix without retaining `Scapy` packets.

    Packet payloads are never cached. Idle active states are evicted. Completed
    prefixes retain only small flow-state records until session expiry.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=output.stem + ".", suffix=".sqlite.tmp", dir=output.parent
    )
    os.close(fd)
    connection = sqlite3.connect(name)
    active: OrderedDict[tuple, _Flow] = OrderedDict()
    count = 0
    watermark = 0
    initial_stat = _stat(path)
    if initial_stat != identity["stat"]:
        connection.close()
        Path(name).unlink(missing_ok=True)
        raise RuntimeError(f"PCAP changed before parsing: {path}")
    try:
        connection.execute("PRAGMA journal_mode=OFF")  # Unpublished temporary DB only.
        connection.execute(
            "CREATE TABLE flows (id INTEGER PRIMARY KEY, n INTEGER NOT NULL, x BLOB NOT NULL)"
        )
        connection.execute("CREATE TABLE meta (json TEXT NOT NULL)")

        def flush(flow: _Flow) -> None:
            if flow.rows:
                array = np.asarray(flow.rows, dtype="<f8").T.copy(order="C")
                connection.execute(
                    "INSERT INTO flows VALUES (?, ?, ?)",
                    (flow.identity, array.shape[1], array.tobytes()),
                )
                flow.rows = None

        for packet in _iter_packet_records(path):
            watermark = max(watermark, packet.time_ns)
            if options.idle_timeout > 0:
                cutoff = watermark - int(options.idle_timeout * 1_000_000_000)
                while active and next(iter(active.values())).last_ns < cutoff:
                    _, old = active.popitem(last=False)
                    flush(old)
            src = (packet.src, packet.sport)
            dst = (packet.dst, packet.dport)
            endpoints = tuple(sorted((src, dst)))
            key = (packet.version, 6, *endpoints)
            flow = active.get(key)
            bare_syn = bool(packet.flags & 2) and not bool(packet.flags & 16)
            # Same-ISN SYN retransmissions do not create a new connection.
            new_syn = (
                flow is not None
                and bare_syn
                and (
                    flow.syn_sequence != packet.sequence
                    or flow.reset
                    or len(flow.fin_directions) == 2
                )
            )
            if new_syn:
                flush(flow)
                del active[key]
                flow = None
            if flow is None:
                flow = _Flow(
                    count,
                    src,
                    packet.time_ns,
                    watermark,
                    packet.sequence if bare_syn else None,
                )
                count += 1
                active[key] = flow
            flow.last_ns = watermark
            active.move_to_end(key)
            direction = 1 if src == flow.origin else -1
            if flow.rows is not None:
                elapsed_us = max(0, packet.time_ns - flow.first_ns) / 1000.0
                masks = (1, 2, 4, 8, 16, 32, 128, 64)
                flow.rows.append(
                    [
                        direction,
                        packet.length,
                        elapsed_us,
                        packet.window,
                        *(int(bool(packet.flags & mask)) for mask in masks),
                        packet.ttl,
                        packet.df,
                        packet.mf,
                    ]
                )
                if len(flow.rows) >= options.packet_limit:
                    flush(flow)
            if packet.flags & 1:
                flow.fin_directions.add(direction)
            if packet.flags & 4:
                flow.reset = True
        for flow in active.values():
            flush(flow)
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
        LOG.info("[RAW SAVE] %s: %d TCP sessions", path.name, count)
    finally:
        connection.close()
        Path(name).unlink(missing_ok=True)


def _read_db(path: Path):
    return contextlib.closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    )


def _raw_cache(
    root: Path,
    source: dict[str, Any],
    cache: Path,
    options: PcapOptions,
    implementation: str,
) -> Path:
    identity = {
        "schema": SCHEMA,
        "implementation": implementation,
        "source": str(root / source["path"]),
        "stat": {k: source[k] for k in ("size", "mtime_ns")},
        "sha256": source.get("sha256"),
        "packet_limit": options.packet_limit,
        "idle_timeout": options.idle_timeout,
    }
    output = cache / "raw" / (_digest(identity) + ".sqlite3")
    if output.is_file():
        try:
            with _read_db(output) as connection:
                meta = connection.execute("SELECT json FROM meta").fetchone()
                if meta and json.loads(meta[0]) == identity:
                    connection.execute("SELECT id,n FROM flows LIMIT 1").fetchall()
                    LOG.info("[RAW HIT] %s", source["path"])
                    return output
        except (sqlite3.DatabaseError, ValueError):
            pass
        LOG.warning("[RAW INVALID] rebuilding %s", output)
    LOG.info("[RAW MISS] parsing %s", source["path"])
    _extract_to_sqlite(root / source["path"], output, options, identity)
    return output


def _select_flows(raw_sources, limit: int, minimum: int, seed: int):
    """Reservoir-sample base flows across all files in each class, without padding."""
    selected: dict[int, list[tuple[Path, int, str]]] = defaultdict(list)
    counts: dict[int, int] = defaultdict(int)
    rngs = {
        label: np.random.default_rng(np.random.SeedSequence([seed, label]))
        for label in range(8)
    }
    for source, database in raw_sources:
        label = source["label"]
        with _read_db(database) as connection:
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
    return {
        label: sorted(group, key=lambda x: (x[2], x[1]))
        for label, group in sorted(selected.items())
    }, dict(counts)


def _load_sequence(database: Path, identity: int) -> np.ndarray:
    with _read_db(database) as connection:
        row = connection.execute(
            "SELECT n,x FROM flows WHERE id=?", (identity,)
        ).fetchone()
    if row is None or len(row[1]) != LEN_FEATURES * row[0] * 8:
        raise ValueError(
            f"Invalid raw flow cache {database}, id={identity}; remove this DB and retry"
        )
    return np.frombuffer(row[1], dtype="<f8").reshape(LEN_FEATURES, row[0]).copy()


def _fit(sequence: np.ndarray, length: int) -> np.ndarray:
    output = np.zeros((LEN_FEATURES, length), dtype=np.float32)
    n = min(length, sequence.shape[1])
    output[:, :n] = sequence[:, :n]
    return output


@contextlib.contextmanager
def _isolated_seed(seed: int):
    # The existing simulator uses random and `np.random` globally. Restore both so
    # cache misses do not change the training RNG stream relative to cache hits.
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def _build_arrays(selected, augmentation, simulator_class):
    enabled = any(
        getattr(augmentation, name)
        for name in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    )
    first, last = (int(value) for value in augmentation.simulation_seeds)
    simulator = (
        simulator_class(dataclasses.replace(augmentation, seed=None))
        if enabled
        else None
    )
    arrays, provenance, counts = {}, {}, {}
    for label, references in selected.items():
        sequences = [_load_sequence(db, identity) for db, identity, _ in references]
        base_ids = [f"{db.stem}:{identity}" for db, identity, _ in references]
        samples = [
            _fit(sequence, augmentation.target_seq_len) for sequence in sequences
        ]
        sources = [source for _, _, source in references]
        origins = list(base_ids)
        seeds = [-1] * len(samples)
        if enabled:
            take = augmentation.simulation_samples_perclass
            take = (
                len(sequences)
                if take is None or take <= 0
                else min(take, len(sequences))
            )
            for seed in range(first, last + 1):
                for index in range(take):
                    # Stable per-flow randomness; `simulator.seed` stays None to avoid
                    # reseeding Torch/CUDA or changing cuDNN backend flags.
                    derived = int(
                        _digest([seed, augmentation.seed, base_ids[index]])[:8], 16
                    )
                    with _isolated_seed(derived):
                        sample = simulator.augment_tcp_sequence(sequences[index])
                    if (
                        sample.shape != (LEN_FEATURES, augmentation.target_seq_len)
                        or not np.isfinite(sample).all()
                    ):
                        raise ValueError("TCP simulator returned invalid features")
                    samples.append(np.asarray(sample, dtype=np.float32))
                    origins.append(base_ids[index])
                    sources.append(references[index][2])
                    seeds.append(seed)
        arrays[label] = np.stack(samples, axis=0)[:, None, :, :]
        provenance[f"base_id_{label}"] = np.asarray(origins)
        provenance[f"source_{label}"] = np.asarray(sources)
        provenance[f"seed_{label}"] = np.asarray(seeds, dtype=np.int64)
        counts[str(label)] = {
            "base": len(sequences),
            "augmented": len(samples) - len(sequences),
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
    # Human-readable companion; NPZ itself is the authoritative atomic object.
    _atomic_json(path.with_suffix(".json"), metadata)


def _load_view(path: Path, identity: str, target: int):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            if metadata["cache_key"] != identity:
                raise ValueError("cache key mismatch")
            arrays = {
                int(key[6:]): stored[key]
                for key in stored.files
                if key.startswith("class_")
            }
            if not arrays:
                raise ValueError("empty class cache")
            for label, array in arrays.items():
                if (
                    label not in range(8)
                    or array.ndim != 4
                    or array.shape[1:] != (1, LEN_FEATURES, target)
                ):
                    raise ValueError("cache tensor shape mismatch")
                if (
                    array.shape[0] == 0
                    or array.dtype != np.float32
                    or not np.isfinite(array).all()
                ):
                    raise ValueError("invalid cache values")
        LOG.info("[VIEW HIT] %s", path)
        return arrays
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        LOG.warning("[VIEW INVALID] %s: %s; rebuilding", path, exc)
        return None


def load_pcap_dataset(
    data_config, flows_shape: tuple[int, int]
) -> dict[int, np.ndarray]:
    """Cache-first entry point. Source files must still exist for identity checks.

    Changing augmentation/seed/sample count reuses raw caches. Changing the raw
    prefix cap/timeout/parser implementation invalidates raw caches as required.
    All classes are loaded, not only train labels, matching the existing train()
    function's reuse of numpy_arr for train and test task providers.
    """
    from hypertor.aug.tcp import tor

    options = PcapOptions(**(getattr(data_config, "pcap_options", None) or {}))
    augmentation = data_config.tcp_aug_config
    if augmentation is None:
        raise ValueError("tcp_aug_config is required for direct PCAP loading")
    if augmentation.num_newold_flows != 1:
        raise ValueError("Direct PCAP adapter currently requires --num_newold_flows=1")
    target = augmentation.target_seq_len
    if target <= 0 or options.packet_limit < target or augmentation.drop_seq_len < 1:
        raise ValueError(
            "Require target_seq_len > 0, packet_limit >= target_seq_len, drop_seq_len >= 1"
        )
    if augmentation.drop_seq_len > options.packet_limit:
        raise ValueError("drop_seq_len must not exceed pcap_packet_limit")
    if augmentation.simulate_nagle and augmentation.drop_seq_len < 2:
        raise ValueError("The existing Nagle simulator requires --drop_seq_len>=2")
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
        or options.idle_timeout < 0
        or options.sampling_seed < 0
    ):
        raise ValueError("Invalid PCAP fingerprint/timeout/sampling_seed option")
    height, width = map(int, flows_shape)
    if not 1 <= height <= LEN_FEATURES or width != target:
        raise ValueError(
            f"Use --flows_shape=H,{target} with 1<=H<=LEN_FEATURES; default to 15,{target}"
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
    records = _inventory(root, options)
    try:
        scapy_version = importlib.metadata.version("scapy")
    except importlib.metadata.PackageNotFoundError:
        scapy_version = "not-installed"
    implementation = _digest([_file_sha256(Path(__file__)), scapy_version])
    signature = {
        "schema": SCHEMA,
        "implementation": implementation,
        "simulator_sha256": _file_sha256(Path(tor.__file__)),
        "numpy_version": np.__version__,
        "dataset": dataset,
        "root": str(root),
        "sources": records,
        "classes": CLASS_NAMES,
        "features": FEATURE_NAMES,
        "pcap_options": dataclasses.asdict(options),
        "tcp_augmentation": dataclasses.asdict(augmentation),
        "num_samples_per_label": data_config.num_samples_per_label,
    }
    identity = _digest(signature)
    view_path = cache / "views" / (identity + ".npz")
    output = _load_view(view_path, identity, target)
    if output is None:
        with _build_lock(cache / ".build.lock"):
            output = _load_view(view_path, identity, target)
            if output is None:
                LOG.info("[VIEW MISS] %s", view_path)
                unique, duplicates = _deduplicate(
                    root, records, cache, options.deduplicate
                )
                raw_sources = [
                    (source, _raw_cache(root, source, cache, options, implementation))
                    for source in unique
                ]
                selected, candidates = _select_flows(
                    raw_sources,
                    data_config.num_samples_per_label,
                    augmentation.drop_seq_len,
                    options.sampling_seed,
                )
                if not selected:
                    raise ValueError(
                        "No TCP flow satisfies drop_seq_len; check capture protocol and labels"
                    )
                output, provenance, counts = _build_arrays(
                    selected, augmentation, tor.TCPSequenceSimulator
                )
                if _inventory(root, options) != records:
                    raise RuntimeError(
                        "Source inventory changed during cache build; run again"
                    )
                metadata = {
                    "cache_key": identity,
                    "signature": signature,
                    "counts": counts,
                    "candidate_flows": candidates,
                    "duplicates": duplicates,
                    "available_labels": sorted(output),
                    "class_names": CLASS_NAMES,
                }
                _save_view(view_path, output, provenance, metadata)
                LOG.info("[VIEW SAVE] %s; class counts=%s", view_path, counts)
    LOG.info(
        "[PCAP CLASSES] %s", {label: CLASS_NAMES[label] for label in sorted(output)}
    )
    # Feature selection is a cheap returned view.
    output = {label: array[:, :, :height, :] for label, array in sorted(output.items())}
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
    return output


def validate_episode(data_config, model_config, data) -> None:
    """Readable errors instead of `np.random.choice/KeyError` for unavailable labels."""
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

    sizes = [model_config.num_transformer_samples, model_config.num_cnn_samples]
    if not data_config.balanced_batches:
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
