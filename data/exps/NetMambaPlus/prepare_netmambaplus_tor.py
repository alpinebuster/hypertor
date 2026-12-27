"""Build paired NetMamba+ TEST arrays from a shared HyperTor raw-flow split.
Run in HyperTor's Python environment; no fused Mamba imports.
Every row is one original Flow ID and its clean byte/size/IAT views.
Raw packet metadata is retained for temporary support-only fine-tuning augmentation.
"""

import argparse, contextlib, dataclasses, hashlib, json, logging, os, sys, tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scapy.plist import PacketList

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from hypertor.core.episode_capacity import required_test_flows
from hypertor.core import pcap_cache as pc
from hypertor.aug.tcp.netmambaplus import native_sequence_from_raw
from hypertor.core.episode_capacity import rebalance_split_counts

NAMES = ("Browsing", "Chat", "Email", "File Transfer", "P2P", "Audio", "Video", "VoIP")
BYTE_PACKET_NUM = 10
HEADER_BYTES = 80
PAYLOAD_BYTES = 80
BYTES_PER_PACKET = HEADER_BYTES + PAYLOAD_BYTES
BYTE_LEN = BYTE_PACKET_NUM * BYTES_PER_PACKET
BYTE_ENCODING = {
    "encoder": "NetMambaPlus.dataset_mm_bi_common.get_packet_feature",
    "flow_mode": "bi",
    "packets_per_flow": BYTE_PACKET_NUM,
    "header_bytes": HEADER_BYTES,
    "payload_bytes": PAYLOAD_BYTES,
    "bytes_per_packet": BYTES_PER_PACKET,
    "byte_length": BYTE_LEN,
    "merge_packet_bytes": True,
}
CACHE_SCHEMA = 13
NETMAMBAPLUS_SEQUENCE_SOURCE_FEATURES = (
    "pkt_dir_seq",
    "pkt_len_seq",
    "pkt_usec_seq",
)


def upstream_paths(root):
    root = Path(root).resolve()
    path = root / "dataset_scripts"
    for module in ("dataset_mm_bi_common.py", "dataset_json_common.py"):
        if not (path / module).is_file():
            raise FileNotFoundError(path / module)
    sys.path.insert(0, str(path))
    return path


def canonical_debias(value):
    # Keep the former local spelling as a CLI alias, but use the exact
    # repository-level NetMamba+ zero_ip_port implementation.
    if value in ("zero_ip_port", "local-zero-ip-port"):
        return "zero_ip_port"
    if value == "none":
        return "none"
    raise ValueError(f"Unsupported NetMamba+ byte debias strategy: {value}")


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


def make_encoder(args):
    upstream_paths(args.netmamba_root)
    from dataset_mm_bi_common import get_packet_feature

    debias = None
    if canonical_debias(args.debias) == "zero_ip_port":
        # This is the helper shipped in the official NetMamba+ dataset_scripts.
        # It zeros IP addresses and TCP/UDP ports without recomputing checksums.
        from dataset_json_common import zero_ip_port

        debias = zero_ip_port

    def encode(packets):
        copies = PacketList([pkt.copy() for pkt in packets[:BYTE_PACKET_NUM]])
        if debias is not None:
            processed = debias(copies)
            if processed is None or len(processed) != len(copies):
                raise RuntimeError("zero_ip_port returned an invalid packet list")
            copies = processed

        byte_rows = np.zeros((BYTE_PACKET_NUM, BYTES_PER_PACKET), dtype=np.uint8)
        for index, packet in enumerate(copies):
            header, payload = get_packet_feature(
                packet, HEADER_BYTES, PAYLOAD_BYTES, True
            )
            header = np.asarray(header)
            payload = np.asarray(payload)
            if header.shape != (HEADER_BYTES,) or payload.shape != (PAYLOAD_BYTES,):
                raise ValueError("Unexpected upstream bidirectional packet byte layout")
            values = np.concatenate((header, payload))
            if (
                not np.isfinite(values).all()
                or ((values < 0) | (values > 255) | (values != np.floor(values))).any()
            ):
                raise ValueError("Invalid byte values from upstream encoder")
            byte_rows[index] = values.astype(np.uint8)
        return byte_rows.reshape(BYTE_LEN)

    return encode


def replay_test_flows(path, database, wanted_ids, args, pc, encode):
    """Replay exact Flow IDs for Scapy bytes and clean raw-flow sequences.

    In DarkFlow mode the raw sequence comes from the DarkFlow flow table, or
    from the schema-compatible Scapy fallback recorded in the cache.
    Byte prefixes are always decoded by Scapy in either replay path.
    """
    def paired(flow, expected, prefix, lengths, times):
        if expected.shape[1] < args.min_flow_packets:
            raise RuntimeError(f"Selected flow {flow.identity} has insufficient packets")
        # Keep the exact capture-order time row for FT; encode IAT separately.
        return encode(prefix), expected.copy(), int(flow.protocol)

    return pc._replay_selected_flows(path, database, wanted_ids, paired)


def expected_rows(manifest, pool="test"):
    pairs = [
        (int(c), fid)
        for c, ids in sorted(manifest[pool].items(), key=lambda x: int(x[0]))
        for fid in ids
    ]
    return np.asarray([c for c, _ in pairs], dtype=np.int64), np.asarray(
        [fid for _, fid in pairs]
    )


def read_valid_cache(path, key, manifest, args, signature=None):
    """Check the cache identity and exact ordered Test Flow IDs before reuse."""
    if not path.is_file():
        return False

    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            if (
                meta.get("schema") != CACHE_SCHEMA
                or meta.get("input_features") != [
                    "native_packet_bytes",
                    "signed_packet_size_sequence"
                    if args.size_key == "signed_sizes"
                    else "packet_size_sequence",
                    "packet_inter_arrival_time_sequence",
                ]
                or meta.get("sequence_source_features")
                != list(NETMAMBAPLUS_SEQUENCE_SOURCE_FEATURES)
                or meta.get("pcap_flow_mode") != pc.FLOW_MODE
                or meta.get("pcap_backend") != args.pcap_backend
                or meta.get("sequence_source") != pc.sequence_source_from_manifest(
                    args.pcap_backend, meta.get("effective_capture_modes")
                )
                or meta.get("aug_variants") != 0
                or meta.get("test_augmented_samples") != 0
                or meta.get("support_augmented_samples") != 0
                or meta.get("augmentation_protocol")
                != "disabled_clean_support_clean_query"
                or meta.get("byte_backend") != "scapy"
                or meta.get("byte_encoding") != BYTE_ENCODING
                or meta.get("byte_debias") != canonical_debias(args.debias)
                or (
                    signature is not None
                    and meta.get("effective_capture_modes")
                    != signature.get("effective_capture_modes")
                )
                or (signature is not None and meta.get("signature") != signature)
                or meta.get("cache_key") != key
                or meta.get("split_manifest") != manifest
                or meta.get("pool") != getattr(args, "pool", "test")
            ):
                return False
            labels, ids = expected_rows(manifest, getattr(args, "pool", "test"))
            m = len(labels)
            if not np.array_equal(z["labels"], labels) or not np.array_equal(
                z["flow_id"], ids
            ):
                return False

            protocols = z["protocols"]
            if (
                protocols.shape != (m,)
                or protocols.dtype != np.uint8
                or not np.isin(protocols, [0, 6, 17]).all()
            ):
                return False
            raw, headers = z["raw_sequence"], z["tcp_headers"]
            if (raw.shape != (m, pc.LEN_FEATURES, args.seqlen) or raw.dtype != np.float64
                or not np.isfinite(raw).all() or headers.shape != (m, args.seqlen)
                or headers.dtype != np.uint8 or not np.isin(raw[:, 0], [-1, 0, 1]).all()
                or not np.any(raw[:, 0] != 0, axis=1).all()):
                return False
            if meta.get("support_augmented_samples") != 0:
                return False
            if z["bytes"].shape != (m, BYTE_LEN) or z["bytes"].dtype != np.uint8:
                return False

            lim = 3000 if args.size_key == "signed_sizes" else 1500
            for name, shape, lower, upper in (
                ("sizes", (m, args.seqlen), 0, lim),
                ("intervals", (m, args.seqlen), 0.5, 1),
                ("aug_sizes", (m, 0, args.seqlen), 0, lim),
                ("aug_intervals", (m, 0, args.seqlen), 0.5, 1),
            ):
                a = z[name]
                if (
                    a.shape != shape
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                    or ((a < lower) | (a > upper)).any()
                ):
                    return False
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def effective_capture_manifest(raw_sources):
    """Describe the parser and flow mode actually used for every source PCAP."""
    rows = [
        {
            "path": str(source.get("path", "")),
            "parser_backend": source.get("_effective_parser_backend"),
            "flow_mode": source.get("_effective_flow_mode"),
            "fallback_reason": source.get("_fallback_reason"),
        }
        for source, _database in raw_sources
    ]
    return sorted(rows, key=lambda row: row["path"])


def prepare(args):
    args.debias = canonical_debias(args.debias)
    if int(args.aug_variants) != 0:
        raise ValueError(
            "NetMamba+ few-shot preparation is clean-only: its outer Train cache "
            "is used for Validation and its outer Test cache for Support/Query. "
            "Augmented views are therefore prohibited."
        )
    root = Path(args.data_pcap_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    base = Path(args.cache_dir).expanduser().resolve()
    raw_cache = base / "pcap" / args.dataset
    options = pc.PcapOptions(
        recursive=args.recursive,
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        active_timeout=getattr(args, "active_timeout", 120),
        label_map=str(Path(args.label_map).expanduser().resolve())
        if args.label_map
        else "",
        strict_labels=not args.skip_unknown_labels,
        deduplicate=args.deduplicate,
        fingerprint=args.fingerprint,
        sampling_seed=args.pcap_sampling_seed,
        include_udp=args.include_udp,
        parser_backend=getattr(args, "pcap_backend", "darkflow"),
        fallback_backend=getattr(args, "pcap_fallback_backend", "scapy"),
    )
    records = pc._inventory(root, options)
    raw_cache_version = pc.RAW_CACHE_VERSION
    with pc._build_lock(raw_cache / ".build.lock"):
        unique, duplicates = pc._deduplicate(
            root, records, raw_cache, options.deduplicate
        )
        raw_sources, skipped_pcaps = pc._collect_raw_sources(
            root, unique, raw_cache, options
        )
        capture_modes = effective_capture_manifest(raw_sources)
        sequence_source = pc.sequence_source_from_manifest(
            options.parser_backend, capture_modes
        )
        pc._log_raw_flow_inventory(raw_sources, options)
        selected, candidates = pc._select_flows(
            raw_sources,
            args.samples_per_label,
            args.min_flow_packets,
            options.sampling_seed,
        )

    if len(selected) < 2:
        raise ValueError(f"Fewer than two eligible classes: {candidates}")
    if pc._inventory(root, options) != records:
        raise RuntimeError("PCAP inventory changed during raw extraction")

    min_test_flows = required_test_flows(
        args.k_shot,
        args.q_query,
        adaptive_k=getattr(args, "adaptive_query", False),
    )
    tr, te, split_stats = split_flow_references(
        selected, args.train_fraction, args.split_seed, min_test_flows
    )
    manifest = {
        "train": _flow_reference_manifest(tr),
        "test": _flow_reference_manifest(te),
    }
    train_ids = [fid for ids in manifest["train"].values() for fid in ids]
    test_ids = [fid for ids in manifest["test"].values() for fid in ids]
    if len(set(train_ids + test_ids)) != len(train_ids) + len(test_ids):
        raise RuntimeError("Duplicate or overlapping original Flow IDs")

    pool = getattr(args, "pool", "test")
    active = tr if pool == "train" else te
    digest = pc._digest(manifest)
    length_definition = "Raw pkt_len_seq (IP length), independent of byte replay"
    encoder_root = upstream_paths(args.netmamba_root)
    encoder_files = {
        str(f.relative_to(encoder_root)): pc._file_sha256(f)
        for f in sorted(encoder_root.rglob("*.py"))
        if f.is_file()
    }
    signature = {
        "schema": "netmambaplus-hypertor-clean-paired-v9-bi-byte-layout",
        "pool": pool,
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "skipped_pcaps": skipped_pcaps,
        "effective_capture_modes": capture_modes,
        "duplicates": duplicates,
        "raw_cache_version": raw_cache_version,
        "numpy_version": np.__version__,
        "pcap_options": dataclasses.asdict(options),
        "include_udp": bool(args.include_udp),
        "selection": {
            "samples_per_label": args.samples_per_label,
            "min_flow_packets": args.min_flow_packets,
        },
        "split": {
            "train_fraction": args.train_fraction,
            "split_seed": args.split_seed,
            "minimum_test_flows": min_test_flows,
            "k_shot": int(args.k_shot),
            "q_query": int(args.q_query),
            "adaptive_query": bool(args.adaptive_query),
            "manifest_sha256": digest,
        },
        "input_features": [
            "native_packet_bytes",
            "signed_packet_size_sequence" if args.size_key == "signed_sizes" else "packet_size_sequence",
            "packet_inter_arrival_time_sequence",
        ],
        "byte_encoding": BYTE_ENCODING,
        "byte_debias": canonical_debias(args.debias),
        "sequence_source_features": list(NETMAMBAPLUS_SEQUENCE_SOURCE_FEATURES),
        "native_representation": {
            "flow_mode": "bi",
            "size_key": args.size_key,
            "debias": canonical_debias(args.debias),
            "seq_len": int(args.seqlen),
            "byte_length": BYTE_LEN,
            "byte_encoding": BYTE_ENCODING,
            "byte_backend": "scapy",
            "length_definition": length_definition,
            "sequence_source": sequence_source,
        },
        "byte_backend": "scapy",
        "augmentation_protocol": "disabled_clean_support_clean_query",
        "aug_variants": 0,
        "support_augmentation": False,
        "query_augmentation": False,
        "encoder_files": encoder_files,
        "adapter_sha256": pc._file_sha256(Path(__file__)),
    }
    key = pc._digest(signature)
    out = (
        Path(args.output).expanduser().resolve()
        if args.output
        else base / "netmambaplus" / args.dataset / f"{key}.npz"
    )
    if out.suffix != ".npz":
        raise ValueError("--output must end with .npz")
    pc.log_pcap_view_hash(key, args.dataset, f"netmambaplus/{pool}", out)

    # An explicit output still has its full fingerprint checked, unlike a shell file-exists check
    with pc._build_lock(out.with_suffix(".lock")):
        if not args.rebuild_cache and read_valid_cache(
            out, key, manifest, args, signature
        ):
            print(f"[NETMAMBAPLUS CACHE HIT] {out}")
            return out
        encode = make_encoder(args)
        wanted = defaultdict(set)
        for refs in active.values():
            for db, identity, _ in refs:
                wanted[Path(db)].add(int(identity))

        sources = {Path(db): source for source, db in raw_sources}
        paired = {}
        for db, ids in wanted.items():
            paired[db] = replay_test_flows(
                root / sources[db]["path"], db, ids, args, pc, encode
            )
        labels, ids = expected_rows(manifest, pool)
        bs, ss, ts, avs, avt, protocols = [], [], [], [], [], []
        raw_sequences, tcp_headers = [], []
        for c, refs in sorted(active.items()):
            for db, identity, _ in refs:
                b, raw, protocol = paired[Path(db)][int(identity)]
                raw_prefix = pc._fit(raw, args.seqlen)
                s, t = native_sequence_from_raw(raw_prefix, args.size_key, seq_len=args.seqlen)
                raw_sequences.append(raw_prefix)
                headers = pc._load_tcp_headers(Path(db), int(identity))
                if len(headers) != raw.shape[1]:
                    raise ValueError("Raw sequence and TCP headers are not aligned")
                padded_headers = np.zeros(args.seqlen, dtype=np.uint8)
                padded_headers[:min(args.seqlen, len(headers))] = headers[:args.seqlen]
                tcp_headers.append(padded_headers)
                bs.append(b)
                ss.append(s)
                ts.append(t)
                protocols.append(protocol)
                avs.append(np.empty((0, args.seqlen), dtype=np.float32))
                avt.append(np.empty((0, args.seqlen), dtype=np.float32))
        if pc._inventory(root, options) != records:
            raise RuntimeError("PCAP inventory changed during paired cache build")

        meta = {
            "schema": CACHE_SCHEMA,
            "dataset": args.dataset,
            "pool": pool,
            "split_protocol": "hypertor_flow_level_class_stratified",
            "train_fraction": args.train_fraction,
            "split_seed": args.split_seed,
            "minimum_test_flows": int(min_test_flows),
            "k_shot": int(args.k_shot),
            "q_query": int(args.q_query),
            "adaptive_query": bool(args.adaptive_query),
            "split_manifest": manifest,
            "split_manifest_sha256": digest,
            "cache_key": key,
            "config": vars(args),
            "signature": signature,
            "split_stats": split_stats,
            "train_flow_counts": {str(c): len(r) for c, r in tr.items()},
            "test_flow_counts": {str(c): len(r) for c, r in te.items()},
            "eligible_flow_counts": {str(c): int(n) for c, n in candidates.items()},
            "duplicate_pcap_files": len(duplicates),
            "seq_len": int(args.seqlen),
            "size_key": args.size_key,
            "input_features": signature["input_features"],
            "sequence_source_features": list(NETMAMBAPLUS_SEQUENCE_SOURCE_FEATURES),
            "byte_length": BYTE_LEN,
            "byte_encoding": BYTE_ENCODING,
            "byte_debias": canonical_debias(args.debias),
            "byte_backend": "scapy",
            "byte_source": "scapy_packet_decoder",
            "length_definition": length_definition,
            "sequence_source": sequence_source,
            "iat_unit": "seconds",
            "raw_time_representation": "capture_order_relative_microseconds",
            "iat_policy": "stable_chronological_difference_after_augmentation",
            "direction_definition": "First-observed bidirectional endpoint",
            "effective_capture_modes": capture_modes,
            "effective_parser_backends": sorted(
                {str(row.get("parser_backend")) for row in capture_modes}
            ),
            "effective_flow_modes": sorted(
                {str(row.get("flow_mode")) for row in capture_modes}
            ),
            "fallback_pcaps": [
                row for row in capture_modes if row.get("fallback_reason")
            ],
            "byte_augmentation": False,
            "aug_variants": 0,
            "support_augmented_samples": 0,
            "test_augmented_samples": 0,
            "augmentation_protocol": "disabled_clean_support_clean_query",
            "byte_debias": canonical_debias(args.debias),
            "include_udp": bool(args.include_udp),
            "pcap_flow_mode": options.flow_mode,
            "pcap_backend": options.parser_backend,
            "pcap_fallback_backend": options.fallback_backend,
            "idle_timeout": args.idle_timeout,
            "active_timeout": options.active_timeout,
            "deduplicate": args.deduplicate,
            "protocol_counts": {
                str(proto): int(np.sum(np.asarray(protocols) == proto))
                for proto in (0, 6, 17)
            },
            "tcp_config": None,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix=out.stem + ".", suffix=".tmp.npz", dir=out.parent
        )
        os.close(fd)
        tmp = Path(name)
        try:
            np.savez_compressed(
                tmp,
                flow_id=ids,
                labels=labels,
                protocols=np.asarray(protocols, dtype=np.uint8),
                bytes=np.stack(bs),
                sizes=np.stack(ss),
                intervals=np.stack(ts),
                raw_sequence=np.stack(raw_sequences),
                tcp_headers=np.stack(tcp_headers),
                aug_sizes=np.stack(avs),
                aug_intervals=np.stack(avt),
                metadata=np.asarray(json.dumps(meta, allow_nan=False)),
            )
            if not read_valid_cache(tmp, key, manifest, args, signature):
                raise RuntimeError("Paired cache validation failed before publish")
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"[NETMAMBAPLUS CACHE SAVE] {out}")
        print(
            json.dumps(
                {"split_manifest_sha256": digest, "split_stats": split_stats}, indent=2
            )
        )
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netmamba-root", default=str(Path(__file__).resolve().parent))
    p.add_argument("--hypertor-root", required=True)
    p.add_argument("--data-pcap-dir", "--pcap-dir", dest="data_pcap_dir", required=True)
    p.add_argument(
        "--dataset", required=True, choices=["cicdarknet", "tcub", "safesurf2025", "sc"]
    )
    p.add_argument("--cache-dir", default="./cache")
    p.add_argument(
        "--output",
        help="Optional explicit .npz path; otherwise content-addressed in cache-dir",
    )
    p.add_argument(
        "--print-cache-path",
        action="store_true",
        help="Only cache path on stdout; logs on stderr",
    )
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--label-map", default="")
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-udp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to UDP and ICMPv4/v6 flows; default is TCP-only",
    )
    p.add_argument(
        "--pcap-backend",
        choices=("darkflow", "scapy"),
        default="darkflow",
        help="PCAP parser for flow/sequence extraction; NetMamba+ byte decoding always uses Scapy",
    )
    p.add_argument(
        "--pcap-fallback-backend",
        choices=("none", "scapy"),
        default="scapy",
        help="Fallback for supported DarkFlow compatibility/binding failures",
    )
    p.add_argument("--skip-unknown-labels", action="store_true")
    p.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fingerprint", choices=["stat", "sha256"], default="stat")
    p.add_argument(
        "--flow-mode",
        choices=["bi"],
        default="bi",
        help="Shared HyperTor IDs require bidirectional flows",
    )
    p.add_argument(
        "--size-key", choices=["sizes", "signed_sizes"], default="signed_sizes"
    )
    p.add_argument(
        "--debias",
        choices=["zero_ip_port", "local-zero-ip-port", "none"],
        default="zero_ip_port",
    )
    p.add_argument("--idle-timeout", type=float, default=30.0)
    p.add_argument("--active-timeout", type=int, default=120)
    p.add_argument("--seqlen", "--seq-len", dest="seqlen", type=int, default=20)
    p.add_argument("--packet-limit", type=int, default=None)
    p.add_argument(
        "--min-flow-packets",
        "--min-packets",
        dest="min_flow_packets",
        type=int,
        default=5,
    )
    p.add_argument(
        "--samples-per-label",
        type=int,
        default=0,
        help="Cap before train/test splitting; 0 retains all eligible flows",
    )
    p.add_argument(
        "--pcap-sampling-seed",
        "--data-seed",
        dest="pcap_sampling_seed",
        type=int,
        default=2026,
    )
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--k-shot", type=int, default=10)
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument(
        "--adaptive-query",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reserve only the minimum disjoint Test flows, then resolve K/Q "
            "independently per class from actual original-Flow capacity."
        ),
    )
    p.add_argument(
        "--pool",
        choices=["train", "test"],
        default="test",
        help="Train pool is reserved for adaptation validation",
    )
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument(
        "--aug-variants",
        type=int,
        default=0,
        help="Deprecated compatibility flag; must be 0 because Validation/Test pools are clean-only",
    )
    p.add_argument("--aug-seed", type=int, default=2000)
    for flag in ("nagle", "packet-shift", "packet-loss", "packet-duplication"):
        p.add_argument(
            "--" + flag,
            action=argparse.BooleanOptionalAction,
            default=flag == "nagle",
        )
    p.add_argument("--max-rate", type=float, default=0.05)
    p.add_argument("--max-rtt", type=float, default=0.011)
    p.add_argument("--mss", type=int, default=1460)
    a = p.parse_args()
    if a.packet_limit is None:
        a.packet_limit = max(256, a.seqlen)
    a.debias = canonical_debias(a.debias)
    if a.aug_variants != 0:
        p.error(
            "--aug-variants must be 0: this adapter uses clean Validation/Test pools"
        )
    if (
        not 0 < a.train_fraction < 1
        or min(
            a.split_seed,
            a.pcap_sampling_seed,
            a.aug_seed,
            a.samples_per_label,
        )
        < 0
        or min(a.k_shot, a.q_query) < 1
        or not 16 <= a.seqlen <= 1024
        or a.packet_limit < a.seqlen
        or a.packet_limit > 1024
        or not 2 <= a.min_flow_packets <= a.packet_limit
        or not np.isfinite(a.idle_timeout)
        or a.idle_timeout < 0
        or not 0 <= a.aug_variants <= 4
        or not 0 <= a.max_rate < 1
        or not np.isfinite(a.max_rtt)
        or a.max_rtt <= 0
        or a.mss < 1
    ):
        p.error("Invalid preprocessing or split configuration")
    logging.basicConfig(level=logging.INFO)
    if a.print_cache_path:
        with contextlib.redirect_stdout(sys.stderr):
            out = prepare(a)
        print(out)
    else:
        prepare(a)


if __name__ == "__main__":
    main()
