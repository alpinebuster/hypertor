"""Build paired NetMamba+ TEST arrays from a shared HyperTor raw-flow split.
Run in HyperTor's Python environment; no fused Mamba imports.
Every row is one original test Flow ID and its paired native byte/size/IAT views.
"""

import argparse, contextlib, dataclasses, hashlib, importlib.metadata, json, logging, os, random, sys, tempfile
import zipfile
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
from scapy.plist import PacketList
from scapy.all import IP, IPv6, TCP, UDP, PcapReader
from scapy.layers.inet6 import IPv6ExtHdrFragment

from dataset_debias_common import zero_ip_port

NAMES = ("Browsing", "Chat", "Email", "File Transfer", "P2P", "Audio", "Video", "VoIP")
L = 20
MTU = 1500


def native_sequence(lengths, iat, size_key):
    """Equivalent to upstream process_bi_flow_data, including its clipped padding."""
    lengths = np.asarray(lengths, dtype=np.float64)[:L]
    iat = np.asarray(iat, dtype=np.float64)[:L]
    if (
        len(lengths) != len(iat)
        or not len(iat)
        or not np.isfinite(lengths).all()
        or not np.isfinite(iat).all()
        or (iat < 0).any()
    ):
        raise ValueError("invalid raw size/IAT")
    shift = MTU if size_key == "signed_sizes" else 0
    values = lengths if shift else np.abs(lengths)
    # Upstream pads with PAD_ID (+MTU for signed sizes), then clips to MTU or 2*MTU.
    size = np.full(L, MTU + shift, dtype=np.float32)
    size[: len(values)] = np.clip(values + shift, 0, MTU + shift)
    times = np.ones(L, dtype=np.float32)
    times[: len(iat)] = 1.0 - 1.0 / (2.0 + iat)
    return size, times


def augmented_sequence(raw, simulator, size_key, seed):
    state, ns = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        if raw.shape[1] < 2 and simulator.aug_config.simulate_nagle:
            # Upstream Nagle assumes at least two packets. No synthetic packet is invented.
            y = raw.copy()
        else:
            y = simulator.augment_tcp_sequence(raw)
    finally:
        random.setstate(state)
        np.random.set_state(ns)
    if y.ndim != 2 or y.shape[0] != raw.shape[0] or not np.isfinite(y).all():
        raise ValueError("unexpected TCP simulator result")
    # Direction 0 is padding, not a real packet. Valid zero IATs must be retained.
    y = y[:, y[0] != 0]
    if not y.shape[1] or not np.isin(y[0], [-1, 1]).all() or (y[1] < 0).any():
        raise ValueError("invalid augmented packet sequence")
    # Some synthetic timestamps can become non-monotonic; clamp without reordering packets.
    elapsed = np.maximum.accumulate(np.maximum(y[2].astype(np.float64), 0))
    iat = np.diff(elapsed, prepend=elapsed[0]) / 1e6
    return native_sequence(y[0] * y[1], iat, size_key)


def upstream_paths(root):
    root = Path(root).resolve()
    path = root / "dataset_scripts"
    if not (path / "dataset_mm_bi_common.py").is_file():
        raise FileNotFoundError(path / "dataset_mm_bi_common.py")
    sys.path.insert(0, str(path))
    for f in path.rglob("dataset_debias_common.py"):
        sys.path.insert(0, str(f.parent))
    return path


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


def make_encoder(args):
    upstream_paths(args.netmamba_root)
    from dataset_mm_bi_common import get_packet_feature

    debias = None
    if args.debias == "zero_ip_port":
        def debias(packets):
            # The released helper is TCP-oriented. Apply it to TCP packets and
            # anonymize UDP addresses/ports with the equivalent local operation
            tcp_packets = PacketList([pkt for pkt in packets if TCP in pkt])
            processed_tcp = []
            if tcp_packets:
                processed = zero_ip_port(tcp_packets)
                if processed is None or len(processed) != len(tcp_packets):
                    raise RuntimeError(
                        "zero_ip_port returned an invalid TCP packet list"
                    )
                processed_tcp = iter(processed)

            output = []
            for pkt in packets:
                if TCP in pkt:
                    output.append(next(processed_tcp))
                    continue
                if UDP in pkt:
                    ip = pkt[IP] if IP in pkt else pkt[IPv6]
                    ip.src = ip.dst = "0.0.0.0" if IP in pkt else "::"
                    pkt[UDP].sport = pkt[UDP].dport = 0
                    if IP in pkt:
                        pkt[IP].chksum = None
                    pkt[UDP].chksum = None
                output.append(pkt)
            return PacketList(output)
    elif args.debias == "local-zero-ip-port":
        def debias(packets):
            for pkt in packets:
                ip = pkt[IP] if IP in pkt else pkt[IPv6]
                ip.src = ip.dst = "0.0.0.0" if IP in pkt else "::"
                if TCP in pkt:
                    pkt[TCP].sport = pkt[TCP].dport = 0
                    pkt[TCP].chksum = None
                elif UDP in pkt:
                    pkt[UDP].sport = pkt[UDP].dport = 0
                    pkt[UDP].chksum = None
                if IP in pkt:
                    pkt[IP].chksum = None
            return packets

    def encode(packets):
        copies = PacketList([pkt.copy() for pkt in packets[:5]])
        if debias is not None:
            copies = debias(copies)
            if copies is None:
                raise RuntimeError("zero_ip_port did not return packets")
        if len(copies) != len(packets[:5]):
            raise RuntimeError("Byte debias changed the packet count")

        b = np.zeros((5, 320), dtype=np.uint8)
        for j, pkt in enumerate(copies):
            h, v = get_packet_feature(pkt, 80, 240, True)
            h, v = np.asarray(h), np.asarray(v)
            if h.shape != (80,) or v.shape != (240,):
                raise ValueError("Unexpected upstream packet byte layout")
            values = np.concatenate((h, v))
            if (
                not np.isfinite(values).all()
                or ((values < 0) | (values > 255) | (values != np.floor(values))).any()
            ):
                raise ValueError("Invalid byte values from upstream encoder")
            b[j] = values.astype(np.uint8)
        return b.reshape(1600)

    return encode


def replay_test_flows(path, database, wanted_ids, args, pc, encode):
    """Replay HyperTor TCP/UDP flow IDs and verify each selected raw feature prefix.

    The raw SQLite cache does not contain packet bytes or native frame lengths.
    The replay preserves the original NetMamba+ len(packet) / rounded IAT
    convention, but uses HyperTor's bidirectional Flow IDs and direction.
    Any discrepancy with the raw cache is fatal.
    """
    wanted_ids = {int(i) for i in wanted_ids}
    if not wanted_ids:
        return {}
    active = OrderedDict()
    result, full_counts = {}, {}
    count = 0
    watermark = 0
    idle_ns = (
        max(1, int(args.idle_timeout * 1_000_000_000)) if args.idle_timeout > 0 else 0
    )
    masks = (1, 2, 4, 8, 16, 32, 128, 64)

    def finish(flow):
        identity = flow["id"]
        if identity not in wanted_ids:
            return
        if identity in result:
            raise RuntimeError(f"Duplicate replay ID {database.name}:{identity}")
        expected = pc._load_sequence(database, identity)
        actual = np.asarray(flow["features"], dtype="<f8").T
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise RuntimeError(
                f"HyperTor feature prefix mismatch: {database.name}:{identity}"
            )
        if (
            actual.shape != (pc.LEN_FEATURES, len(flow["lengths"]))
            or actual.shape[1] < args.min_flow_packets
        ):
            raise RuntimeError(f"Invalid replay prefix: {database.name}:{identity}")

        # Preserve the original NetMamba+ native lengths and nonnegative rounded IAT
        # The remaining rows are HyperTor's unmodified raw feature rows
        raw = expected.copy()
        iat = np.asarray(flow["iat"], dtype=np.float64)
        raw[1] = np.asarray(flow["lengths"], dtype=np.float64)
        raw[2] = np.cumsum(iat) * 1e6
        result[identity] = (encode(flow["packets"]), raw, iat, int(flow["protocol"]))
        full_counts[identity] = flow["full_n"]

    with PcapReader(str(path)) as reader:
        for pkt in reader:
            time_ns = int(pkt.time * 1_000_000_000)
            tcp = pkt.getlayer(TCP)
            udp = pkt.getlayer(UDP) if args.include_udp else None
            if tcp is not None:
                transport, protocol = tcp, 6
                flags, seq, window = int(tcp.flags), int(tcp.seq), int(tcp.window)
            elif udp is not None:
                transport, protocol = udp, 17
                flags = seq = window = 0
            else:
                continue

            ip = transport.underlayer
            while ip is not None and not isinstance(ip, (IP, IPv6)):
                ip = ip.underlayer
            if ip is None:
                continue
            ipv4 = isinstance(ip, IP)
            if ipv4 and (int(ip.frag) != 0 or (int(ip.flags) & 1)):
                continue
            if IPv6ExtHdrFragment in ip:
                continue

            src, dst = (
                (str(ip.src), int(transport.sport)),
                (str(ip.dst), int(transport.dport)),
            )
            key = (4 if ipv4 else 6, protocol, *sorted((src, dst)))
            watermark = max(watermark, time_ns)
            if idle_ns:
                cutoff = watermark - idle_ns
                while active and next(iter(active.values()))["last_ns"] <= cutoff:
                    _, old = active.popitem(last=False)
                    finish(old)

            flow = active.get(key)
            bare_syn = protocol == 6 and bool(flags & 2) and not bool(flags & 16)
            if (
                flow is not None
                and bare_syn
                and (flow["syn"] != seq or flow["origin"] != src)
            ):
                finish(flow)
                del active[key]
                flow = None
            if flow is None:
                flow = dict(
                    id=count,
                    origin=src,
                    protocol=protocol,
                    first_ns=time_ns,
                    last_ns=watermark,
                    syn=seq if bare_syn else None,
                    full_n=0,
                )
                if count in wanted_ids:
                    flow.update(
                        features=[], lengths=[], iat=[], packets=[], prev_time=None
                    )
                count += 1
                active[key] = flow

            flow["last_ns"] = watermark
            flow["full_n"] += 1
            active.move_to_end(key)
            if flow["id"] in wanted_ids and len(flow["features"]) < args.packet_limit:
                ipflags = int(ip.flags) if ipv4 else 0
                flow["features"].append(
                    [
                        1 if src == flow["origin"] else -1,
                        len(ip),
                        max(0, time_ns - flow["first_ns"]) / 1000.0,
                        window,
                        *(int(bool(flags & mask)) for mask in masks),
                        int(ip.ttl if ipv4 else ip.hlim),
                        int(bool(ipflags & 2)),
                        int(bool(ipflags & 1)),
                    ]
                )
                flow["lengths"].append(len(pkt))
                prev = flow["prev_time"]
                flow["iat"].append(
                    0.0 if prev is None else max(0.0, round(float(pkt.time - prev), 6))
                )
                flow["prev_time"] = pkt.time
                if len(flow["packets"]) < 5:
                    flow["packets"].append(pkt)
            if protocol == 6 and flags & (1 | 4):
                finish(flow)
                del active[key]

    for flow in active.values():
        finish(flow)
    with pc._read_db(database) as connection:
        expected_count = int(
            connection.execute("SELECT COUNT(*) FROM flows").fetchone()[0]
        )
        expected_counts = {}
        wanted = sorted(wanted_ids)
        for start in range(0, len(wanted), 500):
            chunk = wanted[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT id, packet_count FROM flow_stats WHERE id IN ({placeholders})",
                chunk,
            )
            expected_counts.update({int(i): int(n) for i, n in rows})

    if (
        count != expected_count
        or set(result) != wanted_ids
        or full_counts != expected_counts
    ):
        raise RuntimeError(
            f"HyperTor replay inventory/count mismatch: {path}; no cache published"
        )

    return result


def expected_rows(manifest):
    pairs = [
        (int(c), fid)
        for c, ids in sorted(manifest["test"].items(), key=lambda x: int(x[0]))
        for fid in ids
    ]
    return np.asarray([c for c, _ in pairs], dtype=np.int64), np.asarray(
        [fid for _, fid in pairs]
    )


def read_valid_cache(path, key, manifest, args):
    """Check the cache identity and exact ordered Test Flow IDs before reuse."""
    if not path.is_file():
        return False

    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            if (
                meta.get("schema") != 4
                or meta.get("aug_variants") != 0
                or meta.get("test_augmented_samples") != 0
                or meta.get("cache_key") != key
                or meta.get("split_manifest") != manifest
                or meta.get("pool") != "test"
            ):
                return False
            labels, ids = expected_rows(manifest)
            m = len(labels)
            if not np.array_equal(z["labels"], labels) or not np.array_equal(
                z["flow_id"], ids
            ):
                return False

            protocols = z["protocols"]
            if (
                protocols.shape != (m,)
                or protocols.dtype != np.uint8
                or not np.isin(protocols, [6, 17]).all()
            ):
                return False
            if z["bytes"].shape != (m, 1600) or z["bytes"].dtype != np.uint8:
                return False

            lim = 3000 if args.size_key == "signed_sizes" else 1500
            for name, shape, lower, upper in (
                ("sizes", (m, L), 0, lim),
                ("intervals", (m, L), 0.5, 1),
                ("aug_sizes", (m, args.aug_variants, L), 0, lim),
                ("aug_intervals", (m, args.aug_variants, L), 0.5, 1),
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


def prepare(args):
    sys.path.insert(0, str(Path(args.hypertor_root).expanduser().resolve()))
    from hypertor.core import pcap_cache as pc
    from hypertor.aug.tcp import tor

    root = Path(args.data_pcap_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    base = Path(args.cache_dir).expanduser().resolve()
    raw_cache = base / "pcap" / args.dataset
    options = pc.PcapOptions(
        recursive=args.recursive,
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        label_map=str(Path(args.label_map).expanduser().resolve())
        if args.label_map
        else "",
        strict_labels=not args.skip_unknown_labels,
        deduplicate=not args.no_deduplicate,
        fingerprint=args.fingerprint,
        sampling_seed=args.pcap_sampling_seed,
        include_udp=args.include_udp,
    )
    records = pc._inventory(root, options)
    scapy_version = importlib.metadata.version("scapy")
    implementation = pc._digest([pc._file_sha256(Path(pc.__file__)), scapy_version])
    with pc._build_lock(raw_cache / ".build.lock"):
        unique, duplicates = pc._deduplicate(
            root, records, raw_cache, options.deduplicate
        )
        raw_sources = [
            (s, pc._raw_cache(root, s, raw_cache, options, implementation))
            for s in unique
        ]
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
    tr, te, split_stats = split_flow_references(
        selected, args.train_fraction, args.split_seed
    )
    manifest = {
        "train": _flow_reference_manifest(tr),
        "test": _flow_reference_manifest(te),
    }
    train_ids = [fid for ids in manifest["train"].values() for fid in ids]
    test_ids = [fid for ids in manifest["test"].values() for fid in ids]
    if len(set(train_ids + test_ids)) != len(train_ids) + len(test_ids):
        raise RuntimeError("Duplicate or overlapping original Flow IDs")

    digest = pc._digest(manifest)
    aug_config = None
    if args.aug_variants:
        aug_config = tor.TCPAugmentationConfig(
            simulate_nagle=args.nagle,
            simulate_packet_shift=args.packet_shift,
            simulate_packet_loss=args.packet_loss,
            simulate_packet_duplication=args.packet_duplication,
            target_seq_len=L,
            drop_seq_len=args.min_flow_packets,
            seed=None,
            max_rate=args.max_rate,
            max_rtt=args.max_rtt,
            mss=args.mss,
        )
    encoder_root = upstream_paths(args.netmamba_root)
    encoder_files = {
        str(f.relative_to(encoder_root)): pc._file_sha256(f)
        for f in sorted(encoder_root.rglob("*.py"))
        if f.is_file()
    }
    signature = {
        "schema": "netmambaplus-hypertor-test-paired-clean-only",
        "dataset": args.dataset,
        "root": str(root),
        "records": records,
        "duplicates": duplicates,
        "raw_implementation": implementation,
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
            "manifest_sha256": digest,
        },
        "native_representation": {
            "flow_mode": "bi",
            "size_key": args.size_key,
            "debias": args.debias,
            "seq_len": L,
            "byte_length": 1600,
            "length_definition": "native len(packet)",
        },
        "aug_config": dataclasses.asdict(aug_config) if aug_config else None,
        "aug_variants": 0,
        "test_augmentation": False,
        "aug_seed": args.aug_seed,
        "encoder_files": encoder_files,
        "simulator_sha256": pc._file_sha256(Path(tor.__file__)),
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

    # An explicit output still has its full fingerprint checked, unlike a shell file-exists check
    with pc._build_lock(out.with_suffix(".lock")):
        if not args.rebuild_cache and read_valid_cache(out, key, manifest, args):
            print(f"[NETMAMBAPLUS CACHE HIT] {out}")
            return out
        simulator = tor.TCPSequenceSimulator(aug_config) if aug_config else None
        encode = make_encoder(args)
        wanted = defaultdict(set)
        for refs in te.values():
            for db, identity, _ in refs:
                wanted[Path(db)].add(int(identity))

        sources = {Path(db): source for source, db in raw_sources}
        paired = {}
        for db, ids in wanted.items():
            paired[db] = replay_test_flows(
                root / sources[db]["path"], db, ids, args, pc, encode
            )
        labels, ids = expected_rows(manifest)
        bs, ss, ts, avs, avt, protocols = [], [], [], [], [], []
        for c, refs in sorted(te.items()):
            for db, identity, _ in refs:
                fid = f"{Path(db).stem}:{int(identity)}"
                b, raw, iat, protocol = paired[Path(db)][int(identity)]
                s, t = native_sequence(raw[0] * raw[1], iat, args.size_key)
                aa, tt = [], []
                for j in range(args.aug_variants):
                    if protocol == 6 and simulator is not None:
                        seed = int.from_bytes(
                            hashlib.sha256(
                                f"{args.aug_seed + j}:{fid}".encode()
                            ).digest()[:4],
                            "little",
                        )
                        sa, ta = augmented_sequence(raw, simulator, args.size_key, seed)
                    else:
                        # UDP is retained as observed; TCP-specific simulator is not applied
                        sa, ta = s.copy(), t.copy()
                    aa.append(sa)
                    tt.append(ta)
                bs.append(b)
                ss.append(s)
                ts.append(t)
                protocols.append(protocol)
                avs.append(
                    np.asarray(aa, dtype=np.float32).reshape(args.aug_variants, L)
                )
                avt.append(
                    np.asarray(tt, dtype=np.float32).reshape(args.aug_variants, L)
                )
        if pc._inventory(root, options) != records:
            raise RuntimeError("PCAP inventory changed during paired cache build")

        meta = {
            "schema": 4,
            "dataset": args.dataset,
            "pool": "test",
            "split_protocol": "hypertor_flow_level_class_stratified",
            "train_fraction": args.train_fraction,
            "split_seed": args.split_seed,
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
            "seq_len": L,
            "size_key": args.size_key,
            "byte_length": 1600,
            "length_definition": "native len(packet)",
            "iat_unit": "seconds",
            "direction_definition": "HyperTor bidirectional endpoint origin",
            "byte_augmentation": False,
            "aug_variants": 0,
            "test_augmented_samples": 0,
            "augmentation_protocol": "none_clean_support_clean_query",
            "byte_debias": args.debias,
            "include_udp": bool(args.include_udp),
            "protocol_counts": {
                str(proto): int(np.sum(np.asarray(protocols) == proto))
                for proto in (6, 17)
            },
            "tcp_config": dataclasses.asdict(aug_config) if aug_config else None,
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
                aug_sizes=np.stack(avs),
                aug_intervals=np.stack(avt),
                metadata=np.asarray(json.dumps(meta, allow_nan=False)),
            )
            if not read_valid_cache(tmp, key, manifest, args):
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
    p.add_argument(
        "--netmamba-root", default=str(Path(__file__).resolve().parent.parent)
    )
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
    p.add_argument("--recursive", action="store_true")
    p.add_argument(
        "--include-udp",
        action="store_true",
        help="Include UDP 5-tuple flows in the HyperTor pool",
    )
    p.add_argument("--skip-unknown-labels", action="store_true")
    p.add_argument("--no-deduplicate", action="store_true")
    p.add_argument("--fingerprint", choices=["stat", "sha256"], default="stat")
    p.add_argument(
        "--flow-mode",
        choices=["bi"],
        default="bi",
        help="Shared HyperTor IDs require bidirectional flows",
    )
    p.add_argument("--size-key", choices=["sizes", "signed_sizes"], default="sizes")
    p.add_argument(
        "--debias",
        choices=["zero_ip_port", "local-zero-ip-port", "none"],
        default="zero_ip_port",
    )
    p.add_argument("--idle-timeout", type=float, default=120.0)
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument(
        "--min-flow-packets",
        "--min-packets",
        dest="min_flow_packets",
        type=int,
        default=3,
    )
    p.add_argument(
        "--samples-per-label",
        type=int,
        default=100,
        help="Cap before train/test splitting; 0 retains all",
    )
    p.add_argument(
        "--pcap-sampling-seed",
        "--data-seed",
        dest="pcap_sampling_seed",
        type=int,
        default=2026,
    )
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--aug-variants", type=int, default=0, help="Must be 0: this adapter builds held-out Test data only")
    p.add_argument("--aug-seed", type=int, default=2000)
    for flag in ("nagle", "packet-shift", "packet-loss", "packet-duplication"):
        p.add_argument(
            "--" + flag,
            action=argparse.BooleanOptionalAction,
            default=flag != "packet-duplication",
        )
    p.add_argument("--max-rate", type=float, default=0.365)
    p.add_argument("--max-rtt", type=float, default=0.011)
    p.add_argument("--mss", type=int, default=1460)
    a = p.parse_args()
    if a.aug_variants != 0:
        p.error("NetMamba+ preparation builds a Test-only cache; augmented Test views are forbidden (set --aug-variants 0)")
    if (
        not 0 < a.train_fraction < 1
        or min(
            a.split_seed,
            a.pcap_sampling_seed,
            a.aug_seed,
            a.aug_variants,
            a.samples_per_label,
        )
        < 0
        or a.packet_limit < L
        or not 2 <= a.min_flow_packets <= a.packet_limit
        or not np.isfinite(a.idle_timeout)
        or a.idle_timeout < 0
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
