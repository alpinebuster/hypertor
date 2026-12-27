#!/usr/bin/env python3
"""Validate the 115 CLE-TFE ISCX-Tor CATE flows against pcap_cache/DarkFlow.

CLE-TFE's CATE lists name SplitCap bidirectional TCP flows by source capture
and canonical 5-tuple. HyperTor/DarkFlow additionally expires a flow on its
active/idle timeout, so one CATE 5-tuple can legitimately map to several
DarkFlow subflows. This validator aggregates those subflows and checks their
full packet counts against an independent Scapy scan of the source capture.

Run from the HyperTor repository root:
    python scripts/validate_iscx_tor_cate_flows.py

Only the raw per-PCAP SQLite cache is needed here; the normalized model-view
cache is downstream of flow extraction and is intentionally not constructed.
The normal pcap_cache DarkFlow -> Scapy fallback policy is preserved.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hypertor.core import pcap_cache as pc  # noqa: E402

CATE_DIR = ROOT / "data/exps/CLE-TFE/CATE/ISCX-Tor"
PCAP_DIR = ROOT / "data/_traces/_raw/ISCX-Tor-NonTor-2017/Tor"
CLASSES = {
    "Browsing": "CATE_ISCX_Tor_Browsing.txt",
    "Chat": "CATE_ISCX_Tor_Chat.txt",
    "Email": "CATE_ISCX_Tor_Mail.txt",
    "File Transfer": "CATE_ISCX_Tor_File.txt",
    "P2P": "CATE_ISCX_Tor_P2P.txt",
    "Audio": "CATE_ISCX_Tor_Audio-Streaming.txt",
    "Video": "CATE_ISCX_Tor_Video-Streaming.txt",
    "VoIP": "CATE_ISCX_Tor_VoIP.txt",
}
REF_RE = re.compile(
    r"^(?P<capture>.+?\.pcap)\.TCP_"
    r"(?P<src>\d+(?:-\d+){3})_(?P<sport>\d+)_"
    r"(?P<dst>\d+(?:-\d+){3})_(?P<dport>\d+)\.pcap$",
)


def endpoint(ip: str, port: int) -> tuple[str, int]:
    return ip.replace("-", "."), int(port)


def canonical_tuple(src: str, sport: int, dst: str, dport: int):
    a, b = endpoint(src, sport), endpoint(dst, dport)
    return tuple(sorted((a, b)))


def format_tuple(key) -> str:
    if key is None:
        return ""
    return f"{key[0][0]}:{key[0][1]}<->{key[1][0]}:{key[1][1]}"


def load_references(cate_dir: Path):
    refs = []
    for label, filename in CLASSES.items():
        path = cate_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing CATE reference list: {path}")
        for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            name = raw.strip()
            if not name:
                continue
            match = REF_RE.match(name)
            if not match:
                refs.append({
                    "label": label, "reference": name, "line": line_no,
                    "capture": "", "tuple": None, "status": "INVALID_REFERENCE",
                })
                continue
            refs.append({
                "label": label,
                "reference": name,
                "line": line_no,
                "capture": match.group("capture"),
                "tuple": canonical_tuple(
                    match.group("src"), match.group("sport"),
                    match.group("dst"), match.group("dport"),
                ),
                "five_tuple": format_tuple(canonical_tuple(
                    match.group("src"), match.group("sport"),
                    match.group("dst"), match.group("dport"),
                )),
                "status": "PENDING",
            })
    return refs


def source_inventory(root: Path):
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pcap", ".pcapng"}
    )
    records = []
    for path in files:
        stat = path.stat()
        records.append({
            "path": path.relative_to(root).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "label": 0,
        })
    return files, records


def packet_tuple(packet):
    """Return a direction-independent IPv4/IPv6 TCP 5-tuple, or None."""
    try:
        from scapy.layers.inet import IP, TCP
        from scapy.layers.inet6 import IPv6

        ip = packet.getlayer(IP)
        if ip is None:
            ip = packet.getlayer(IPv6)
        tcp = packet.getlayer(TCP)
        if ip is None or tcp is None:
            return None
        return canonical_tuple(ip.src, tcp.sport, ip.dst, tcp.dport)
    except Exception:
        return None


def inspect_native_cache(database: Path, pcap: Path):
    """Group native DarkFlow subflows by 5-tuple and count source TCP packets.

    native_flow_meta stores only a bounded ordinal prefix (at least five
    ordinals), not every packet ordinal. The first ordinal identifies each
    subflow; flow_stats.packet_count retains the full packet count. Therefore
    aggregate packet_count across subflows rather than treating repeated
    5-tuples as duplicate CATE flows.
    """
    import sqlite3
    from scapy.utils import PcapReader

    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT m.id, m.ordinals, s.packet_count "
            "FROM native_flow_meta AS m "
            "JOIN flow_stats AS s ON s.id = m.id ORDER BY m.id"
        ).fetchall()
        capture_row = db.execute("SELECT json FROM capture_stats").fetchone()

    if capture_row is None:
        raise RuntimeError(f"Missing capture_stats in raw cache: {database}")
    capture_stats = json.loads(capture_row[0])

    wanted = {}
    for flow_id, blob, full_packet_count in rows:
        ordinals = pc.np.frombuffer(blob, dtype="<u8")
        if not len(ordinals) or int(ordinals[0]) != int(flow_id):
            raise RuntimeError(f"Invalid first-packet ordinal for DarkFlow flow {flow_id}")
        first_ordinal = int(ordinals[0])
        if first_ordinal in wanted:
            raise RuntimeError(f"Duplicate DarkFlow first-packet ordinal {first_ordinal}")
        wanted[first_ordinal] = (int(flow_id), int(full_packet_count))

    tuple_flows = defaultdict(lambda: {"flow_ids": [], "packet_count": 0})
    source_tuple_counts = Counter()
    mapped_flow_ids = set()
    source_packet_count = 0
    source_tcp_packet_count = 0

    # One sequential pass both maps every DarkFlow subflow's first ordinal and
    # independently counts all TCP packets in the original source PCAP.
    with PcapReader(str(pcap)) as reader:
        for ordinal, packet in enumerate(reader):
            source_packet_count += 1
            key = packet_tuple(packet)
            if key is not None:
                source_tcp_packet_count += 1
                source_tuple_counts[key] += 1

            flow_info = wanted.get(ordinal)
            if flow_info is not None:
                flow_id, full_packet_count = flow_info
                if key is not None:
                    entry = tuple_flows[key]
                    entry["flow_ids"].append(flow_id)
                    entry["packet_count"] += full_packet_count
                    mapped_flow_ids.add(flow_id)

    unmapped_flow_ids = sorted(set(wanted_value[0] for wanted_value in wanted.values()) - mapped_flow_ids)
    for value in tuple_flows.values():
        value["flow_ids"].sort()

    scan_matches_cache = (
        source_packet_count == int(capture_stats.get("packet_count", -1))
        and source_tcp_packet_count == int(capture_stats.get("accepted_packet_count", -1))
        and not unmapped_flow_ids
    )
    return {
        "tuple_flows": dict(tuple_flows),
        "source_tuple_counts": source_tuple_counts,
        "flow_count": len(rows),
        "capture_stats": capture_stats,
        "source_packet_count": source_packet_count,
        "source_tcp_packet_count": source_tcp_packet_count,
        "unmapped_flow_ids": unmapped_flow_ids,
        "scan_matches_cache": scan_matches_cache,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcap-dir", type=Path, default=PCAP_DIR)
    parser.add_argument("--cate-dir", type=Path, default=CATE_DIR)
    parser.add_argument(
        "--cache-dir", type=Path,
        default=ROOT / "data/cache/iscx_tor_cate_validation",
    )
    parser.add_argument(
        "--report", type=Path,
        default=ROOT / "data/exps/CLE-TFE/iscx_tor_cate_validation.csv",
    )
    parser.add_argument("--packet-limit", type=int, default=256)
    parser.add_argument("--idle-timeout", type=float, default=30.0)
    parser.add_argument("--active-timeout", type=int, default=120)
    parser.add_argument(
        "--no-fallback", action="store_true",
        help="Disable Scapy fallback (DarkFlow format failures become errors).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    pcap_dir = args.pcap_dir.expanduser().resolve()
    cate_dir = args.cate_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    refs = load_references(cate_dir)
    if len(refs) != 115:
        print(f"ERROR: expected 115 CATE references, found {len(refs)}", file=sys.stderr)
        return 2
    files, sources = source_inventory(pcap_dir)
    if not files:
        print(f"ERROR: no PCAP/PCAPNG files under {pcap_dir}", file=sys.stderr)
        return 2

    # Each CATE entry names its originating capture before '.TCP_'. Resolve
    # exact basenames first; some CLE-TFE names add a category prefix that is
    # absent from the raw source capture basename.
    by_name = defaultdict(list)
    for path in files:
        by_name[path.name].append(path)
    prefixes = {
        "Browsing": "BROWSING_", "Chat": "CHAT_", "Email": "MAIL_",
        "File Transfer": "FILE-TRANSFER_", "P2P": "P2P_",
        "Audio": "AUDIO_", "Video": "VIDEO_", "VoIP": "VOIP_",
    }
    for ref in refs:
        if ref["status"] != "PENDING":
            continue
        candidates = by_name.get(ref["capture"], [])
        if not candidates:
            prefix = prefixes[ref["label"]]
            capture = ref["capture"]
            if capture.startswith(prefix):
                candidates = by_name.get(capture[len(prefix):], [])
        if len(candidates) == 1:
            ref["pcap_path"] = candidates[0]
        elif not candidates:
            ref["status"] = "MISSING_CAPTURE"
        else:
            ref["status"] = "AMBIGUOUS_CAPTURE"

    selected_relpaths = {
        ref["pcap_path"].relative_to(pcap_dir).as_posix()
        for ref in refs if "pcap_path" in ref
    }
    selected_sources = [source for source in sources if source["path"] in selected_relpaths]
    options = pc.PcapOptions(
        recursive=True,
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        active_timeout=args.active_timeout,
        strict_labels=True,
        deduplicate=False,
        parser_backend="darkflow",
        fallback_backend="none" if args.no_fallback else "scapy",
        include_udp=False,
    )
    ready, errors = pc._collect_raw_sources(pcap_dir, selected_sources, cache_dir, options)
    ready_by_path = {Path(source["path"]): (source, database) for source, database in ready}

    capture_indexes = {}
    for ref in refs:
        if ref["status"] != "PENDING":
            continue
        rel = ref["pcap_path"].relative_to(pcap_dir)
        pair = ready_by_path.get(rel)
        if pair is None:
            ref["status"] = "PCAP_PARSE_ERROR"
            continue

        source, database = pair
        backend = source["_effective_parser_backend"]
        ref["backend"] = backend
        if backend != "darkflow":
            ref["status"] = "UNVERIFIABLE_FALLBACK"
            ref["fallback_reason"] = source.get("_fallback_reason") or ""
            continue

        if rel not in capture_indexes:
            try:
                capture_indexes[rel] = inspect_native_cache(database, ref["pcap_path"])
            except Exception as exc:
                capture_indexes[rel] = {"scan_error": f"{type(exc).__name__}: {exc}"}
        index = capture_indexes[rel]
        if "scan_error" in index:
            ref["status"] = "UNVERIFIABLE_SCAPY_SCAN"
            ref["scan_error"] = index["scan_error"]
            continue

        stats = index["capture_stats"]
        key = ref["tuple"]
        darkflow = index["tuple_flows"].get(key, {"flow_ids": [], "packet_count": 0})
        source_packet_count = int(index["source_tuple_counts"].get(key, 0))
        darkflow_packet_count = int(darkflow["packet_count"])
        subflow_count = len(darkflow["flow_ids"])

        ref.update({
            "darkflow_flow_count": index["flow_count"],
            "darkflow_subflow_count": subflow_count,
            "darkflow_packet_count": darkflow_packet_count,
            "source_tuple_packet_count": source_packet_count,
            "packet_count_delta": darkflow_packet_count - source_packet_count,
            "matched_flow_ids": ",".join(map(str, darkflow["flow_ids"])),
            "source_scan_packet_count": index["source_packet_count"],
            "source_scan_tcp_packet_count": index["source_tcp_packet_count"],
            "darkflow_accepted_packet_count": int(stats.get("accepted_packet_count", 0)),
            "source_scan_matches_cache": index["scan_matches_cache"],
            "capture_integrity": (
                "TRUNCATED_TAIL" if stats.get("truncated_tail_offset") is not None else "COMPLETE"
            ),
            "truncated_tail_offset": stats.get("truncated_tail_offset", ""),
            "unmapped_darkflow_flow_count": len(index["unmapped_flow_ids"]),
        })

        # The Scapy pass is an independent packet-level inventory. Only claim
        # parity if it saw every complete capture record and every TCP packet
        # admitted by DarkFlow, and could map each native flow's first ordinal.
        if not index["scan_matches_cache"]:
            ref["status"] = "UNVERIFIABLE_SCAPY_SCAN"
        elif source_packet_count == 0:
            ref["status"] = "MISSING_SOURCE_TUPLE"
        elif subflow_count == 0:
            ref["status"] = "MISSING_DARKFLOW_FLOW"
        elif darkflow_packet_count != source_packet_count:
            ref["status"] = "PACKET_COUNT_MISMATCH"
        elif stats.get("truncated_tail_offset") is not None:
            ref["status"] = "MATCH_PREFIX_ONLY"
        elif subflow_count > 1:
            ref["status"] = "MATCH_AGGREGATED"
        else:
            ref["status"] = "MATCH"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "label", "reference", "line", "capture", "five_tuple", "status", "backend",
        "darkflow_flow_count", "darkflow_subflow_count", "matched_flow_ids",
        "darkflow_packet_count", "source_tuple_packet_count", "packet_count_delta",
        "source_scan_packet_count", "source_scan_tcp_packet_count",
        "darkflow_accepted_packet_count", "source_scan_matches_cache",
        "capture_integrity", "truncated_tail_offset", "unmapped_darkflow_flow_count",
        "fallback_reason", "scan_error",
    ]
    with report_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for ref in refs:
            row = dict(ref)
            row["capture"] = row.get("capture", "")
            writer.writerow(row)

    counts = Counter(ref["status"] for ref in refs)
    print(f"CATE references : {len(refs)}")
    print(f"Source PCAPs    : {len(files)} (selected {len(selected_sources)})")
    for status in sorted(counts):
        print(f"{status:28s}: {counts[status]}")
    print(f"CSV report      : {report_path}")
    print(f"Raw cache       : {cache_dir}")
    if errors:
        print(f"PCAP parse errors: {len(errors)} (see pcap_cache report/log)")

    # A clean result allows MATCH and MATCH_AGGREGATED. MATCH_PREFIX_ONLY is
    # explicitly partial because the source capture has a recovered tail.
    failures = sum(
        count for status, count in counts.items()
        if status not in {"MATCH", "MATCH_AGGREGATED"}
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
