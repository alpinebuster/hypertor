#!/usr/bin/env python3
"""Build paired NetMamba+ input arrays; run in HyperTor environment.
Uses upstream packet byte encoder and HyperTor TCPSequenceSimulator. No Mamba import.
Each row is a base flow, with original and optional augmented size/IAT views.
"""

import argparse, dataclasses, hashlib, json, os, random, sys
from collections import OrderedDict, defaultdict
from pathlib import Path
import numpy as np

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
    if y.ndim != 2 or y.shape[0] != 3 or not np.isfinite(y).all():
        raise ValueError("unexpected TCP simulator result")
    # Direction 0 is padding, not a real packet. Valid zero IATs must be retained.
    y = y[:, y[0] != 0]
    if not y.shape[1] or not np.isin(y[0], [-1, 1]).all() or (y[1] < 0).any():
        raise ValueError("invalid augmented packet sequence")
    # Some synthetic timestamps can become non-monotonic; clamp without reordering packets.
    elapsed = np.maximum.accumulate(np.maximum(y[2].astype(np.float64), 0))
    iat = np.diff(elapsed, prepend=elapsed[0]) / 1e6
    return native_sequence(y[0] * y[1], iat, size_key)


def raw_row(lengths, iat, direction=None):
    lengths, iat = (
        np.asarray(lengths, dtype=np.float64),
        np.asarray(iat, dtype=np.float64),
    )
    if (
        lengths.ndim != 1
        or lengths.shape != iat.shape
        or not len(lengths)
        or not np.isfinite(lengths).all()
        or not np.isfinite(iat).all()
        or (iat < 0).any()
    ):
        raise ValueError("invalid raw row")
    dirs = np.where(lengths < 0, -1, 1) if direction is None else np.asarray(direction)
    return np.stack([dirs, np.abs(lengths), np.cumsum(iat) * 1e6])


def byte_strings(data):
    result = np.zeros((5, 320), dtype=np.uint8)
    if not isinstance(data, list) or not data:
        raise ValueError("empty byte data")
    for j, s in enumerate(data[:5]):
        if not isinstance(s, str):
            raise ValueError(
                "expected merged native strings; use merge_packet_bytes=True"
            )
        v = [int(x) for x in s.split()]
        if len(v) != 320 or any(x < 0 or x > 255 for x in v):
            raise ValueError(
                "expected native 80-header + 240-payload bytes per packet; regenerate JSON"
            )
        result[j] = v
    return result.reshape(1600)


def upstream_paths(root):
    root = Path(root).resolve()
    path = root / "dataset_scripts"
    if not (path / "dataset_mm_bi_common.py").is_file():
        raise FileNotFoundError(path / "dataset_mm_bi_common.py")
    sys.path.insert(0, str(path))
    for f in path.rglob("dataset_debias_common.py"):
        sys.path.insert(0, str(f.parent))
    return path


def split_capture(path, mode, timeout, packet_limit):
    """Scapy TCP prefix splitter. Mirrors HyperTor idle/SYN/FIN policy for bi mode.
    Not claimed byte-for-byte identical to HyperTor parser. Only prefix retained.
    """
    from scapy.all import PcapReader, IP, IPv6, TCP

    active = OrderedDict()
    watermark = -float("inf")
    index = 0
    with PcapReader(str(path)) as reader:
        for pkt in reader:
            if TCP not in pkt or (IP not in pkt and IPv6 not in pkt):
                continue
            ip = pkt[IP] if IP in pkt else pkt[IPv6]
            tcp = pkt[TCP]
            # Skip tunneled IP/TCP with a different outer transport layer.
            if isinstance(ip, IP) and (
                int(ip.proto) != 6 or not isinstance(ip.payload, TCP)
            ):
                continue
            src, dst = (str(ip.src), int(tcp.sport)), (str(ip.dst), int(tcp.dport))
            key = (
                int(ip.version),
                *(tuple(sorted((src, dst))) if mode == "bi" else (src, dst)),
            )
            now = float(pkt.time)
            watermark = max(watermark, now)
            while active and watermark - next(iter(active.values()))["last"] >= timeout:
                _, r = active.popitem(last=False)
                yield r["id"], r["packets"]
            flags = int(tcp.flags)
            opening = bool(flags & 2) and not bool(flags & 16)
            syn = (src, int(tcp.seq)) if opening else None
            r = active.get(key)
            if r is not None and opening and r["syn"] != syn:
                del active[key]
                yield r["id"], r["packets"]
                r = None
            if r is None:
                r = {"id": index, "last": watermark, "syn": syn, "packets": []}
                index += 1
                active[key] = r
            r["last"] = watermark
            active.move_to_end(key)
            if len(r["packets"]) < packet_limit:
                r["packets"].append(pkt)
            if flags & 5:
                del active[key]
                yield r["id"], r["packets"]
    for r in active.values():
        yield r["id"], r["packets"]


def pcap_rows(args, infer_label):
    upstream_paths(args.netmamba_root)
    from dataset_mm_bi_common import get_packet_feature
    from scapy.all import IP, IPv6

    debias = None
    if args.debias == "zero_ip_port":
        try:
            from dataset_debias_common import zero_ip_port
        except ImportError as exc:
            raise ImportError(
                "Official dataset_debias_common not found; use upstream processed JSON, locate the module, or explicitly select --debias local-zero-ip-port"
            ) from exc
        debias = zero_ip_port
    elif args.debias == "local-zero-ip-port":
        from scapy.all import TCP

        def debias(packets):
            # Explicit local alternative; not asserted to be byte-identical to upstream.
            for pkt in packets:
                ip = pkt[IP] if IP in pkt else pkt[IPv6]
                ip.src = ip.dst = "0.0.0.0" if IP in pkt else "::"
                pkt[TCP].sport = pkt[TCP].dport = 0
            return packets

    root = Path(args.pcap_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    overrides = json.loads(Path(args.label_map).read_text()) if args.label_map else {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".pcap", ".pcapng"):
            continue
        rel = p.relative_to(root).as_posix()
        label = infer_label(rel, overrides)
        if label is None:
            continue
        for index, packets in split_capture(
            p, args.flow_mode, args.idle_timeout, args.packet_limit
        ):
            if len(packets) < args.min_packets:
                continue
            # Native lengths and timestamp differences, BEFORE anonymizing the byte copy.
            ip0 = packets[0][IP] if IP in packets[0] else packets[0][IPv6]
            sign = []
            sizes = []
            iat = []
            for j, pkt in enumerate(packets):
                ip = pkt[IP] if IP in pkt else pkt[IPv6]
                sign.append(1 if str(ip.src) == str(ip0.src) else -1)
                sizes.append(len(pkt))
                iat.append(
                    0.0
                    if j == 0
                    else max(0.0, round(float(pkt.time - packets[j - 1].time), 6))
                )
            # Native extraction uses lengths before de-biasing; zero_ip_port should preserve length.
            copies = [p.copy() for p in packets[:5]]
            if debias is not None:
                from scapy.plist import PacketList

                copies = debias(PacketList(copies))
                if copies is None:
                    raise RuntimeError("upstream zero_ip_port did not return packets")
            b = np.zeros((5, 320), dtype=np.uint8)
            for j, pkt in enumerate(copies):
                h, v = get_packet_feature(pkt, 80, 240, True)
                if len(h) != 80 or len(v) != 240:
                    raise ValueError("unexpected upstream byte layout")
                b[j] = h + v
            lengths = np.asarray(sizes) * np.asarray(sign)
            yield (
                label,
                f"{rel}#{index}",
                b.reshape(1600),
                raw_row(lengths, iat),
                np.asarray(iat),
            )


def json_rows(args, class_id):
    data = json.loads(Path(args.data_json).read_text())
    overrides = json.loads(Path(args.label_map).read_text()) if args.label_map else {}
    for index, item in enumerate(data):
        name = item["name"]
        value = overrides.get(name, name)
        if value is None:
            continue
        label = class_id(value)
        key = "signed_sizes" if "signed_sizes" in item else "sizes"
        if args.size_key == "signed_sizes" and key != "signed_sizes":
            raise ValueError("signed checkpoint requires signed source sizes")
        lengths = np.asarray([float(x) for x in item[key].split()][: args.packet_limit])
        iat = np.asarray(
            [float(x) for x in item["intervals"].split()][: args.packet_limit]
        )
        if len(lengths) < args.min_packets:
            continue
        yield (
            label,
            f"{item.get('pcap_file', 'json')}#{index}",
            byte_strings(item["data"]),
            raw_row(lengths, iat),
            iat,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--netmamba-root", default=str(Path(__file__).resolve().parent.parent)
    )
    p.add_argument("--hypertor-root", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pcap-dir")
    g.add_argument("--data-json")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--dataset", required=True, choices=["cicdarknet", "tcub", "safesurf2025", "sc"]
    )
    p.add_argument("--label-map")
    p.add_argument("--flow-mode", choices=["bi", "uni"], default="bi")
    p.add_argument("--size-key", choices=["sizes", "signed_sizes"], default="sizes")
    p.add_argument(
        "--debias",
        choices=["zero_ip_port", "local-zero-ip-port", "none"],
        default="zero_ip_port",
    )
    p.add_argument("--idle-timeout", type=float, default=120)
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument("--min-packets", type=int, default=1)
    p.add_argument("--samples-per-label", type=int, default=100)
    p.add_argument("--data-seed", type=int, default=2026)
    p.add_argument("--aug-variants", type=int, default=2)
    p.add_argument("--aug-seed", type=int, default=2000)
    for name in ["nagle", "packet-shift", "packet-loss", "packet-duplication"]:
        p.add_argument(
            "--" + name,
            action=argparse.BooleanOptionalAction,
            default=name != "packet-duplication",
        )
    p.add_argument("--max-rate", type=float, default=0.365)
    p.add_argument("--max-rtt", type=float, default=0.011)
    p.add_argument("--mss", type=int, default=1460)
    a = p.parse_args()
    if (
        a.aug_variants < 0
        or a.samples_per_label < 0
        or a.packet_limit < 20
        or a.min_packets < 1
        or a.idle_timeout <= 0
    ):
        p.error("invalid preprocessing limits")
    if a.flow_mode == "uni" and a.size_key == "signed_sizes" and not a.data_json:
        p.error("signed size mode requires bidirectional source")
    sys.path.insert(0, str(Path(a.hypertor_root).resolve()))
    from hypertor.core.pcap_cache import infer_label, _class_id

    simulator = None
    aug_config = None
    if a.aug_variants:
        from hypertor.aug.tcp.tor import TCPAugmentationConfig, TCPSequenceSimulator

        aug_config = TCPAugmentationConfig(
            simulate_nagle=a.nagle,
            simulate_packet_shift=a.packet_shift,
            simulate_packet_loss=a.packet_loss,
            simulate_packet_duplication=a.packet_duplication,
            target_seq_len=L,
            seed=None,
            max_rate=a.max_rate,
            max_rtt=a.max_rtt,
            mss=a.mss,
        )
        simulator = TCPSequenceSimulator(aug_config)
    rows = json_rows(a, _class_id) if a.data_json else pcap_rows(a, infer_label)
    pools = defaultdict(list)
    counts = defaultdict(int)
    rngs = {
        i: np.random.default_rng(np.random.SeedSequence([a.data_seed, i]))
        for i in range(8)
    }
    for label, flow_id, b, raw, iat in rows:
        if label not in rngs:
            raise ValueError("global class outside 0..7")
        counts[label] += 1
        pool = pools[label]
        rec = (flow_id, b, raw, iat)
        if not a.samples_per_label or len(pool) < a.samples_per_label:
            pool.append(rec)
        else:
            j = int(rngs[label].integers(counts[label]))
            if j < a.samples_per_label:
                pool[j] = rec
    if len(pools) < 2:
        raise ValueError(f"Fewer than two classes: {dict(counts)}")
    ids = []
    ys = []
    bs = []
    ss = []
    ts = []
    avs = []
    avt = []
    for label, pool in sorted(pools.items()):
        for flow_id, b, raw, iat in pool:
            s, t = native_sequence(raw[0] * raw[1], iat, a.size_key)
            aa = []
            tt = []
            for j in range(a.aug_variants):
                seed = int.from_bytes(
                    hashlib.sha256(f"{a.aug_seed + j}:{flow_id}".encode()).digest()[:4],
                    "little",
                )
                sa, ta = augmented_sequence(raw, simulator, a.size_key, seed)
                aa.append(sa)
                tt.append(ta)
            ids.append(flow_id)
            ys.append(label)
            bs.append(b)
            ss.append(s)
            ts.append(t)
            avs.append(np.asarray(aa, dtype=np.float32).reshape(a.aug_variants, L))
            avt.append(np.asarray(tt, dtype=np.float32).reshape(a.aug_variants, L))
    meta = {
        "schema": 1,
        "dataset": a.dataset,
        "config": vars(a),
        "tcp_config": dataclasses.asdict(aug_config) if aug_config else None,
        "counts": dict(counts),
        "kept": {k: len(v) for k, v in pools.items()},
        "seq_len": L,
        "size_key": a.size_key,
        "byte_length": 1600,
        "length_definition": "native len(packet)",
        "iat_unit": "seconds",
        "byte_augmentation": False,
        "byte_debias": "upstream_json_as_supplied" if a.data_json else a.debias,
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(
        tmp,
        flow_id=np.asarray(ids),
        labels=np.asarray(ys, dtype=np.int64),
        bytes=np.stack(bs),
        sizes=np.stack(ss),
        intervals=np.stack(ts),
        aug_sizes=np.stack(avs),
        aug_intervals=np.stack(avt),
        metadata=np.asarray(json.dumps(meta)),
    )
    os.replace(tmp, out)
    print(json.dumps(meta, indent=2))
    print("Saved:", out)


if __name__ == "__main__":
    """Run in HyperTor's Python environment.
    python prepare_netmambaplus_tor.py \
        --netmamba-root /workspace/NetMambaPlus \
        --hypertor-root /workspace/hypertor \
        --dataset sc \
        --pcap-dir /data/sc/test \
        --flow-mode bi \
        --size-key sizes \
        --samples-per-label 100 \
        --packet-limit 256 \
        --aug-variants 2 \
        --aug-seed 2000 \
        --output /data/netmambaplus_cache/sc.npz
    """
    main()
