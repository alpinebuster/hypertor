#!/usr/bin/env python3
"""Validate the 115 CLE-TFE ISCX-Tor CATE flows against pcap_cache/DarkFlow.

CLE-TFE's CATE lists name SplitCap bidirectional TCP flows by source capture
and canonical 5-tuple. HyperTor/DarkFlow additionally expires a flow on its
active/idle timeout, so one CATE 5-tuple can legitimately map to several
DarkFlow subflows. This validator aggregates those subflows and checks their
full packet counts from DarkFlow's native flow inventory.

Run from the HyperTor repository root:
    python scripts/validate_iscx_tor_cate_flows.py

Only the raw per-PCAP SQLite cache is needed here; the normalized model-view
cache is downstream of flow extraction and is intentionally not constructed.
Only the native DarkFlow FlowReader is used; there is no Scapy flow fallback.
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


def inspect_native_cache(database: Path, pcap: Path):
    """Aggregate native DarkFlow subflows by their BasicFlow 5-tuple.

    FlowReader exports the exact BasicFlow endpoints and full packet count.
    No second packet parser is used: the inventory is checked against the
    accepted-packet total reported by the same native capture reader.
    """
    import sqlite3

    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT m.id, m.ordinals, s.packet_count, "
            "m.source_ip, m.source_port, m.destination_ip, m.destination_port "
            "FROM native_flow_meta AS m "
            "JOIN flow_stats AS s ON s.id = m.id ORDER BY m.id"
        ).fetchall()
        capture_row = db.execute("SELECT json FROM capture_stats").fetchone()

    if capture_row is None:
        raise RuntimeError(f"Missing capture_stats in raw cache: {database}")
    capture_stats = json.loads(capture_row[0])

    tuple_flows = defaultdict(lambda: {"flow_ids": [], "packet_count": 0})
    mapped_flow_ids = set()
    full_packet_total = 0
    for flow_id, blob, full_packet_count, src, sport, dst, dport in rows:
        ordinals = pc.np.frombuffer(blob, dtype="<u8")
        if not len(ordinals) or int(ordinals[0]) != int(flow_id):
            raise RuntimeError(f"Invalid first-packet ordinal for DarkFlow flow {flow_id}")
        key = canonical_tuple(src, sport, dst, dport)
        entry = tuple_flows[key]
        entry["flow_ids"].append(int(flow_id))
        entry["packet_count"] += int(full_packet_count)
        mapped_flow_ids.add(int(flow_id))
        full_packet_total += int(full_packet_count)

    for value in tuple_flows.values():
        value["flow_ids"].sort()

    accepted_packet_count = int(capture_stats.get("accepted_packet_count", -1))
    scan_matches_cache = (
        full_packet_total == accepted_packet_count
        and len(mapped_flow_ids) == len(rows)
    )
    native_tuple_counts = {
        key: int(value["packet_count"]) for key, value in tuple_flows.items()
    }
    return {
        "tuple_flows": dict(tuple_flows),
        "flow_count": len(rows),
        "capture_stats": capture_stats,
        "capture_record_count": int(capture_stats.get("packet_count", 0)),
        "accepted_tcp_packet_count": accepted_packet_count,
        "native_inventory_matches_cache": scan_matches_cache,
        # Compatibility aliases are native DarkFlow inventory values, not a
        # second packet-level scan.
        "source_tuple_counts": native_tuple_counts,
        "source_packet_count": int(capture_stats.get("packet_count", 0)),
        "source_tcp_packet_count": accepted_packet_count,
        "unmapped_flow_ids": [],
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
        ref["backend"] = source["_effective_parser_backend"]

        if rel not in capture_indexes:
            try:
                capture_indexes[rel] = inspect_native_cache(database, ref["pcap_path"])
            except Exception as exc:
                capture_indexes[rel] = {"scan_error": f"{type(exc).__name__}: {exc}"}
        index = capture_indexes[rel]
        if "scan_error" in index:
            ref["status"] = "UNVERIFIABLE_NATIVE_INVENTORY"
            ref["scan_error"] = index["scan_error"]
            continue

        stats = index["capture_stats"]
        key = ref["tuple"]
        darkflow = index["tuple_flows"].get(key, {"flow_ids": [], "packet_count": 0})
        darkflow_packet_count = int(darkflow["packet_count"])
        subflow_count = len(darkflow["flow_ids"])

        ref.update({
            "darkflow_flow_count": index["flow_count"],
            "darkflow_subflow_count": subflow_count,
            "darkflow_packet_count": darkflow_packet_count,
            "matched_flow_ids": ",".join(map(str, darkflow["flow_ids"])),
            "capture_record_count": index["capture_record_count"],
            "accepted_tcp_packet_count": index["accepted_tcp_packet_count"],
            "native_inventory_matches_cache": index["native_inventory_matches_cache"],
            "capture_integrity": (
                "TRUNCATED_TAIL" if stats.get("truncated_tail_offset") is not None else "COMPLETE"
            ),
            "truncated_tail_offset": stats.get("truncated_tail_offset", ""),
            "unmapped_darkflow_flow_count": len(index["unmapped_flow_ids"]),
        })

        # Every accepted TCP packet must belong to exactly one native flow.
        # CATE matching aggregates timeout-separated subflows by BasicFlow tuple.
        if not index["native_inventory_matches_cache"]:
            ref["status"] = "UNVERIFIABLE_NATIVE_INVENTORY"
        elif darkflow_packet_count == 0:
            ref["status"] = "MISSING_DARKFLOW_FLOW"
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
        "darkflow_packet_count",
        "capture_record_count", "accepted_tcp_packet_count",
        "native_inventory_matches_cache", "capture_integrity", "truncated_tail_offset",
        "scan_error",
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
