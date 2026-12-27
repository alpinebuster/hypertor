"""Native binding, raw-cache contract and capture-order regressions.

Run with DARKFLOW_REQUIRE_NATIVE=1 after installing the extension to make
missing native code a test failure instead of skipping the integration tests.
"""
import dataclasses
import json
import os
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hypertor.core import pcap_cache as pc


def _native_module():
    if os.environ.get("DARKFLOW_REQUIRE_NATIVE") == "1":
        return pc._load_darkflow_native()
    return pytest.importorskip("darkflow_native")


def _tcp(reverse=False, flags=0x12, df=True, mf=False, options=False, seq=10, ack=0):
    src, dst = b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02"
    sport, dport = 12345, 443
    if reverse:
        src, dst, sport, dport = dst, src, dport, sport
    tcp_options = b"\x01\x01\x01\x01" if options else b""
    transport = struct.pack(
        "!HHIIBBHHH", sport, dport, seq, ack,
        (5 + len(tcp_options) // 4) << 4, flags, 4096, 0, 0,
    ) + tcp_options
    ip = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 20 + len(transport), 0,
        (0x4000 if df else 0) | (0x2000 if mf else 0), 64, 6, 0, src, dst,
    )
    return b"\0" * 12 + b"\x08\x00" + ip + transport


def _udp():
    ip = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 28, 0, 0, 55, 17, 0,
        b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02",
    )
    return b"\0" * 12 + b"\x08\x00" + ip + struct.pack("!HHHH", 12346, 53, 8, 0)


def _icmp4(reverse=False):
    src, dst = b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02"
    if reverse:
        src, dst = dst, src
    ip = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 28, 0, 0, 64, 1, 0, src, dst,
    )
    icmp = bytes((0 if reverse else 8, 0, 0, 0, 0, 1, 0, 1))
    return b"\0" * 12 + b"\x08\x00" + ip + icmp


def _icmp6(reverse=False):
    src = bytes.fromhex("20010db8000000000000000000000001")
    dst = bytes.fromhex("20010db8000000000000000000000002")
    if reverse:
        src, dst = dst, src
    ip = struct.pack("!IHBB16s16s", 0x60000000, 8, 58, 64, src, dst)
    icmp = bytes((129 if reverse else 128, 0, 0, 0, 0, 1, 0, 1))
    return b"\0" * 12 + b"\x86\xdd" + ip + icmp

def _frames():
    return [
        (0, _tcp(flags=2)),
        (400, _tcp(reverse=True, flags=0xD1, options=True)),
        (200, _tcp(flags=0x10)),  # timestamp regression must not inflate time
        (1200, _tcp(flags=4, df=False, mf=True)),
        (1400, _udp()),
        (1600, b"\0" * 12 + b"\x08\x06" + b"\0" * 28),  # non-IP
    ]


def _pcap(path, frames=None, linktype=1):
    frames = _frames() if frames is None else frames
    with path.open("wb") as out:
        out.write(struct.pack("<IHHIIII", 0xA1B23C4D, 2, 4, 0, 0, 65535, linktype))
        for ns, frame in frames:
            out.write(struct.pack("<IIII", 1_700_000_000 + ns // 1_000_000_000, ns % 1_000_000_000, len(frame), len(frame)))
            out.write(frame)
    return path


def _ng_block(kind, body):
    body += b"\0" * (-len(body) % 4)
    size = len(body) + 12
    return struct.pack("<II", kind, size) + body + struct.pack("<I", size)


def _pcapng(path):
    with path.open("wb") as out:
        out.write(_ng_block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1)))
        # Ethernet and raw IPv4 interfaces, both with nanosecond resolution.
        for link in (1, 101):
            opts = struct.pack("<HHB3xHH", 9, 1, 9, 0, 0)
            out.write(_ng_block(1, struct.pack("<HHI", link, 0, 65535) + opts))
        for index, (ns, frame) in enumerate(_frames()):
            iface = 1 if index == 1 else 0
            if iface:
                frame = frame[14:]
            ticks = 1_700_000_000_000_000_000 + ns
            out.write(_ng_block(6, struct.pack("<IIIII", iface, ticks >> 32,
                ticks & 0xFFFFFFFF, len(frame), len(frame)) + frame))
    return path


def _identity(source, options):
    return pc._raw_cache_identity(source.parent, {"path": source.name, **pc._stat(source)}, options)


def test_incompatible_binding_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "darkflow_native", SimpleNamespace(API_VERSION=0))
    with pytest.raises(RuntimeError, match="ABI/schema"):
        pc._load_darkflow_native()


def test_native_replay_same_partition(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    source = _pcap(tmp_path / "chat.pcap")
    options = pc.PcapOptions(packet_limit=2, include_udp=True)
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))
    def encode(flow, raw, prefix, lengths, times):
        assert len(prefix) == flow.full_n
        assert bytes(prefix[0]) == _frames()[0][1]
        assert lengths == [54, 58]
        assert int((times[1] - times[0]) * 1_000_000_000) == 400
        return raw.shape
    assert pc._replay_selected_flows(source, output, {0}, encode) == {0: (15, 2)}


def test_native_reference_parity_ordinary_ipv4(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    frames = _frames()
    source = _pcap(tmp_path / "chat.pcap", frames=[*frames[:3], *frames[4:]])
    outputs = []
    for backend in ("darkflow", "scapy"):
        options = pc.PcapOptions(parser_backend=backend)
        output = tmp_path / f"{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        outputs.append(output)
    with pc._read_db(outputs[0]) as a, pc._read_db(outputs[1]) as b:
        query = "SELECT * FROM flow_stats ORDER BY id"
        assert a.execute(query).fetchall() == b.execute(query).fetchall()
        query = "SELECT json FROM capture_stats"
        assert a.execute(query).fetchall() == b.execute(query).fetchall()
    for fid in (0, 3):
        np.testing.assert_array_equal(pc._load_sequence(outputs[0], fid), pc._load_sequence(outputs[1], fid))
        np.testing.assert_array_equal(pc._load_tcp_headers(outputs[0], fid), pc._load_tcp_headers(outputs[1], fid))



def test_native_scapy_parity_reused_tuple_and_syn_ack_first(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    source = _pcap(tmp_path / "generations.pcap", [
        (0, _tcp(reverse=True, flags=0x12)),
        (1000, _tcp(flags=2, seq=0xffffffff)),
        (2000, _tcp(flags=2, seq=0xffffffff)),
        (3000, _tcp(flags=2, seq=50)),
        (4000, _tcp(reverse=True, flags=4)),
        (5000, _tcp(flags=2, seq=50)),
    ])
    outputs = []
    for backend in ("darkflow", "scapy"):
        options = pc.PcapOptions(parser_backend=backend)
        output = tmp_path / f"{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        with pc._read_db(output) as db:
            assert db.execute("SELECT * FROM flow_stats ORDER BY id").fetchall() == [
                (0, 5, 4000, 6), (5, 1, 0, 6)]
        outputs.append(output)
    for fid in (0, 5):
        np.testing.assert_array_equal(pc._load_sequence(outputs[0], fid), pc._load_sequence(outputs[1], fid))
    assert pc._load_sequence(outputs[1], 0)[0].tolist() == [-1, 1, 1, 1, -1]

def _flow_matrix(flow):
    return np.frombuffer(flow[6], dtype="<f8").reshape(15, -1)


def _collect_native_flows(reader, batch_size=1):
    flows = []
    done = False
    while not done:
        batch, stats, done = reader.read_batch(batch_size)
        flows.extend(batch)
    return sorted(flows, key=lambda f: f[0]), stats


def test_native_flow_cache_contract_without_compiler(tmp_path, monkeypatch):
    from decimal import Decimal
    raw = np.zeros((15, 2), dtype="<f8")
    raw[0] = [1, -1]
    raw[1] = [40, 44]
    raw[2] = [0, -1]
    headers = bytes([40, 44])
    indices = np.asarray([1, 3, 5], dtype="<u8").tobytes()
    flow = (1, 6, 3, 99, 102, "TCP Reset", raw.tobytes(), headers, indices)
    calls = []

    class Reader:
        def __init__(self, path, **kwargs):
            calls.append(kwargs)
            self.batches = iter([
                ([], (2, 1, 100_000, 100_000, 0, 0), False),
                ([flow], (6, 3, 99_000, 102_000, 1, 1000), True),
            ])

        def read_batch(self):
            return next(self.batches)

    class Frames:
        def __init__(self, path):
            pass

        def read_selected(self, ids):
            return [(i, {1: 100_000, 3: 99_000, 5: 102_000}[i], 1, 54, bytes([i])) for i in ids]

    class Packet:
        def __init__(self, data):
            self.index = data[0]
            self.time = Decimal({1: 100_000, 3: 99_000, 5: 102_000}.get(self.index, 0)) / 10**9

        def __len__(self):
            return 54

    module = SimpleNamespace(API_VERSION=pc.DARKFLOW_API_VERSION, FEATURE_NAMES=pc.FEATURE_NAMES,
                             FLOW_API_VERSION=pc.DARKFLOW_FLOW_API_VERSION, FlowReader=Reader)
    monkeypatch.setitem(sys.modules, "darkflow_native", module)
    class ScapyReader:
        def __init__(self, path): pass
        def __enter__(self): return iter(Packet(bytes([i])) for i in range(6))
        def __exit__(self, *args): pass
    monkeypatch.setitem(sys.modules, "scapy.all", SimpleNamespace(PcapReader=ScapyReader))
    monkeypatch.setitem(sys.modules, "scapy.utils", SimpleNamespace(EDecimal=Decimal))
    monkeypatch.setattr(pc, "_flow_events", lambda *a: pytest.fail("Python repartition"))
    monkeypatch.setattr(pc, "_iter_packet_records", lambda *a, **kw: pytest.fail("packet ABI used"))
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    options = pc.PcapOptions(packet_limit=2, include_udp=True)
    inventory = {"path": source.name, **pc._stat(source)}
    db = pc._raw_cache(tmp_path, inventory, tmp_path / "cache", options)
    assert calls == [dict(active_timeout=120, idle_timeout=30, expiration_check_interval=5,
                          include_udp=True, packet_limit=2)]
    assert pc._raw_parse_options(options) != pc._raw_parse_options(dataclasses.replace(options, parser_backend="scapy"))
    with pc._read_db(db) as connection:
        assert connection.execute("SELECT x FROM flows").fetchone()[0] == raw.tobytes()
        assert connection.execute("SELECT * FROM flow_stats").fetchall() == [(1, 3, 3000, 6)]
        assert connection.execute("SELECT expire_cause,ordinals FROM native_flow_meta").fetchall() == [("TCP Reset", indices)]
        capture = json.loads(connection.execute("SELECT json FROM capture_stats").fetchone()[0])
        assert capture["flow_count"] == 1 and capture["accepted_packet_count"] == 3
    np.testing.assert_array_equal(pc._load_sequence(db, 1), raw)
    np.testing.assert_array_equal(pc._sequence_for_view(raw)[2], [0, 1])
    np.testing.assert_array_equal(raw[2], [0, -1])

    def encode(flow, sequence, prefix, lengths, times):
        assert flow.full_n == 3 and flow.protocol == 6
        assert [p.index for p in prefix] == [1, 3, 5]
        assert lengths == [54, 54]
        assert times[1] < times[0]
        np.testing.assert_array_equal(sequence, raw)
        return sequence.shape

    monkeypatch.setattr(pc, "_load_darkflow_flow_native", lambda: pytest.fail("native import on byte replay/cache hit"))
    assert pc._replay_selected_flows(source, db, {1}, encode) == {1: (15, 2)}
    assert pc._raw_cache(tmp_path, inventory, tmp_path / "cache", options) == db


def test_native_flow_rejects_unsupported_options_and_incompatible_binding(monkeypatch):
    options = pc.PcapOptions()
    assert pc._raw_parse_options(dataclasses.replace(options, parser_backend="scapy"))["flow_mode"] == pc.FLOW_MODE
    with pytest.raises(ValueError, match="whole nonnegative"):
        pc._raw_parse_options(dataclasses.replace(options, idle_timeout=0.5))
    monkeypatch.setitem(sys.modules, "darkflow_native", SimpleNamespace(
        API_VERSION=pc.DARKFLOW_API_VERSION, FEATURE_NAMES=pc.FEATURE_NAMES,
        FLOW_API_VERSION=pc.DARKFLOW_FLOW_API_VERSION + 1, FlowReader=object, FrameReader=object,
    ))
    with pytest.raises(RuntimeError, match="flow-level ABI"):
        pc._load_darkflow_flow_native()
    module = sys.modules["darkflow_native"]
    module.FLOW_API_VERSION = pc.DARKFLOW_FLOW_API_VERSION
    assert pc._load_darkflow_flow_native() is module
    del module.FLOW_API_VERSION
    with pytest.raises(RuntimeError, match="flow-level ABI"):
        pc._load_darkflow_flow_native()


def test_native_flow_failed_read_never_publishes(tmp_path, monkeypatch):
    class Reader:
        def read_batch(self):
            raise RuntimeError("broken capture")
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    output = tmp_path / "raw.sqlite3"
    options = pc.PcapOptions()
    with pytest.raises(RuntimeError, match="broken capture"):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists() and not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("writer", [_pcap, _pcapng])
def test_real_native_flow_reader_and_cache(tmp_path, writer):
    _native_module()
    module = pc._load_darkflow_flow_native()
    source = writer(tmp_path / "chat.pcap")
    full, stats = _collect_native_flows(module.FlowReader(str(source), include_udp=True))
    assert [f[:3] for f in full] == [(0, 6, 4), (4, 17, 1)]
    assert stats[:2] == (6, 5) and stats[4:] == (1, 200)
    assert full[0][5] == "TCP Reset"
    np.testing.assert_array_equal(_flow_matrix(full[0])[0], [1, -1, 1, 1])
    np.testing.assert_array_equal(_flow_matrix(full[0])[2], [0, 0, 0, 1])
    assert np.frombuffer(full[0][8], dtype="<u8").tolist() == [0, 1, 2, 3]
    options = pc.PcapOptions(packet_limit=2, include_udp=True)
    db = tmp_path / "native.sqlite3"
    pc._extract_to_sqlite(source, db, options, _identity(source, options))
    np.testing.assert_array_equal(pc._load_sequence(db, 0), _flow_matrix(full[0])[:, :2])
    assert pc._load_tcp_headers(db, 0).tolist() == [40, 44]
    with pc._read_db(db) as connection:
        assert connection.execute("SELECT * FROM flow_stats ORDER BY id").fetchall() == [(0, 4, 1000, 6), (4, 1, 0, 17)]
    filtered, stats = _collect_native_flows(module.FlowReader(str(source)))
    assert len(filtered) == 1 and stats[:2] == (6, 4)
    reader = module.FrameReader(str(source))
    assert [r[0] for r in reader.read_selected([0, 2])] == [0, 2]
    assert [r[0] for r in reader.read_selected([4])] == [4]


def test_native_flow_reader_includes_icmpv4_and_icmpv6(tmp_path):
    _native_module()
    module = pc._load_darkflow_flow_native()
    source = _pcap(
        tmp_path / "icmp.pcap",
        frames=[
            (0, _icmp4()),
            (1_000, _icmp4(reverse=True)),
            (2_000, _icmp6()),
            (3_000, _icmp6(reverse=True)),
        ],
    )
    reader = module.FlowReader(str(source), include_udp=True)
    flows, stats = _collect_native_flows(reader)
    assert [(flow[0], flow[1], flow[2]) for flow in flows] == [
        (0, 1, 2), (2, 58, 2)
    ]
    assert stats[:2] == (4, 4)
    assert reader.protocol_packet_counts == (0, 0, 2, 2)
    assert reader.pending_flow_counts == (0, 0)
    for flow in flows:
        matrix = _flow_matrix(flow)
        np.testing.assert_array_equal(matrix[0], [1, -1])
        np.testing.assert_array_equal(matrix[3], [0, 0])
        np.testing.assert_array_equal(matrix[4:12], np.zeros((8, 2)))


def test_real_native_flow_splits_and_signed_time(tmp_path):
    _native_module()
    module = pc._load_darkflow_flow_native()
    frames = [(10_000, _tcp(reverse=True, flags=0x12)), (5_000, _tcp(flags=0x10)),
              (20_000, _tcp(flags=4)), (30_000, _tcp(flags=2)),
              (3_000_000_000, _tcp(flags=0x10)), (4_000_000_000, _udp())]
    path = _pcap(tmp_path / "splits.pcap", frames)
    flows, stats = _collect_native_flows(module.FlowReader(str(path), idle_timeout=1, expiration_check_interval=1, packet_limit=2, include_udp=True))
    assert sorted(f[:3] for f in flows) == [(0, 6, 3), (3, 6, 1), (4, 6, 1), (5, 17, 1)]
    assert {f[0]: f[5] for f in flows} == {0: "TCP Reset", 3: "Idle Timeout", 4: "Exporter Shutdown", 5: "Exporter Shutdown"}
    np.testing.assert_array_equal(_flow_matrix(flows[0])[[0, 2]], [[-1, 1], [0, -5]])
    assert stats[:2] == (6, 6)


def test_real_native_flow_matches_cli(tmp_path):
    """Optional actual CLI parity: same capture/filter/timeouts, ignore export order."""
    import ast
    import csv
    import subprocess
    cli = os.environ.get("DARKFLOW_CLI")
    if not cli:
        pytest.skip("set DARKFLOW_CLI to the compiled DarkFlow CLI")
    _native_module()
    module = pc._load_darkflow_flow_native()
    source = _pcap(tmp_path / "chat.pcap")
    csv_path = tmp_path / "darkflow.csv"
    subprocess.run([cli, "-f", "darkflow", "-o", "csv", "--header", "--drop-contaminant-features",
                    "--active-timeout", "3600", "--idle-timeout", "120", "--expiration-check-interval", "60",
                    "--threads", "1", "--export-path", str(csv_path), "pcap", str(source)], check=True)
    with csv_path.open() as stream:
        rows = csv.DictReader(stream)
        assert tuple(rows.fieldnames) == pc.FEATURE_NAMES
        expected = sorted(np.asarray([ast.literal_eval(row[name]) for name in pc.FEATURE_NAMES], dtype="<f8").tobytes() for row in rows)
    flows, _ = _collect_native_flows(module.FlowReader(str(source), active_timeout=3600, idle_timeout=120, expiration_check_interval=60, include_udp=True))
    assert sorted(f[6] for f in flows) == expected


def test_native_flow_truncated_tail_keeps_complete_prefix_without_compiler(tmp_path, monkeypatch, caplog):
    raw = np.zeros((15, 1), dtype="<f8")
    indices = np.asarray([0], dtype="<u8").tobytes()
    flow = (0, 6, 1, 100, 100, "Exporter Shutdown", raw.tobytes(), bytes([40]), indices)

    class Reader:
        truncated_tail_offset = 94

        def read_batch(self):
            return [flow], (1, 1, 100_000, 100_000, 0, 0), True

    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    options = pc.PcapOptions()
    inventory = {"path": source.name, **pc._stat(source)}
    cache = tmp_path / "cache"
    ready, errors = pc._collect_raw_sources(tmp_path, [inventory], cache, options)
    assert len(ready) == 1 and not errors
    assert ready[0][0]["_effective_parser_backend"] == "darkflow"
    assert ready[0][0]["_effective_flow_mode"] == "darkflow"
    with pc._read_db(ready[0][1]) as connection:
        capture = json.loads(
            connection.execute("SELECT json FROM capture_stats").fetchone()[0]
        )
    assert capture["flow_count"] == 1
    assert capture["truncated_tail_offset"] == 94
    report = json.loads(pc._pcap_error_report_path(tmp_path, cache, options).read_text())
    assert report["skipped_count"] == 0
    assert report["successful_count"] == 1
    assert list(cache.rglob("*.sqlite3")) and not list(cache.rglob("*.tmp"))
    assert "[PCAP TRUNCATED TAIL RECOVERED]" in caplog.text
    assert source.read_bytes() == b"fake capture"


@pytest.mark.parametrize(
    ("requested_mode", "fallback_mode"),
    [("darkflow", "darkflow")],
)
def test_darkflow_unsupported_linktype_falls_back_to_scapy(
    tmp_path, monkeypatch, caplog, requested_mode, fallback_mode
):
    import sqlite3

    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    inventory = {"path": source.name, "label": 1, **pc._stat(source)}
    options = pc.PcapOptions(parser_backend="darkflow")
    calls = []
    database = tmp_path / "fallback.sqlite3"

    def raw_cache(root, entry, cache, effective_options):
        calls.append((effective_options.parser_backend, effective_options.flow_mode))
        if effective_options.parser_backend == "darkflow":
            raise pc.PcapReadError("unsupported PCAP linktype 147")
        assert effective_options.parser_backend == "scapy"
        assert effective_options.flow_mode == fallback_mode
        database.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE capture_stats (json TEXT NOT NULL)")
            connection.execute(
                "INSERT INTO capture_stats VALUES (?)",
                (json.dumps({"flow_count": 3, "packet_count": 20}),),
            )
        return database

    monkeypatch.setattr(pc, "_raw_cache", raw_cache)
    ready, errors = pc._collect_raw_sources(
        tmp_path, [inventory], tmp_path / "cache", options
    )

    assert calls == [("darkflow", requested_mode), ("scapy", fallback_mode)]
    assert len(ready) == 1 and not errors
    effective_source, effective_db = ready[0]
    assert effective_db == database
    assert effective_source["_effective_parser_backend"] == "scapy"
    assert effective_source["_effective_flow_mode"] == fallback_mode
    assert effective_source["_fallback_reason"] == "unsupported PCAP linktype 147"
    report = json.loads(
        pc._pcap_error_report_path(tmp_path, tmp_path / "cache", options).read_text()
    )
    assert report["fallback_count"] == 1 and report["skipped_count"] == 0
    assert report["fallback_pcaps"][0]["flow_count"] == 3
    assert "[PCAP FALLBACK]" in caplog.text


def test_darkflow_fallback_can_be_disabled(tmp_path, monkeypatch):
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    inventory = {"path": source.name, "label": 1, **pc._stat(source)}
    options = pc.PcapOptions(
        parser_backend="darkflow", fallback_backend="none"
    )
    calls = []

    def raw_cache(root, entry, cache, effective_options):
        calls.append(effective_options.parser_backend)
        raise pc.PcapReadError("unsupported PCAP linktype 147")

    monkeypatch.setattr(pc, "_raw_cache", raw_cache)
    with pytest.raises(ValueError, match="No readable PCAP"):
        pc._collect_raw_sources(tmp_path, [inventory], tmp_path / "cache", options)
    assert calls == ["darkflow"]


def test_dataset_statistics_expose_fallback_and_truncated_tail(tmp_path):
    import sqlite3

    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    inventory = {"path": source.name, "label": 0, **pc._stat(source)}
    database = tmp_path / "raw.sqlite3"
    capture = {
        "flow_count": 3,
        "packet_count": 20,
        "accepted_packet_count": 18,
        "first_ns": None,
        "last_ns": None,
        "timestamp_regressions": 0,
        "max_backward_ns": 0,
        "truncated_tail_offset": 100,
    }
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE capture_stats (json TEXT NOT NULL)")
        connection.execute("INSERT INTO capture_stats VALUES (?)", (json.dumps(capture),))
    effective_source = {
        **inventory,
        "_effective_parser_backend": "scapy",
        "_effective_flow_mode": "darkflow",
        "_fallback_reason": "unsupported PCAP linktype 147",
    }
    empty = {label: [] for label in range(len(pc.CLASS_NAMES))}
    candidates = {label: 0 for label in range(len(pc.CLASS_NAMES))}

    statistics = pc._dataset_statistics(
        "sc",
        [inventory],
        [(effective_source, database)],
        empty,
        candidates,
        [],
        "test",
        include_udp=True,
        parser_backend="darkflow",
        fallback_backend="scapy",
    )

    assert statistics["fallback_pcap_files"] == 1
    assert statistics["fallback_pcaps"][0]["flow_mode"] == "darkflow"
    assert statistics["truncated_tail_pcap_files"] == 1
    assert statistics["per_pcap_extraction"][source.name]["parser_backend"] == "scapy"
    assert statistics["effective_flow_modes"] == ["darkflow"]
    assert "five-tuple generation" in statistics["statistics_scope"]["original_flows"]


@pytest.mark.parametrize("cut", [3, 45])
def test_real_native_flow_truncated_pcap_keeps_complete_prefix(tmp_path, cut):
    _native_module()
    module = pc._load_darkflow_flow_native()
    frames = _frames()[:3]  # TCP flow still open; EOF must flush it.
    clean = _pcap(tmp_path / "clean.pcap", frames)
    source = _pcap(tmp_path / "tail.pcap", [*frames, (1400, _udp())])
    offset = clean.stat().st_size
    source.write_bytes(source.read_bytes()[:-cut])  # incomplete UDP payload or record header
    expected, expected_stats = _collect_native_flows(module.FlowReader(str(clean), include_udp=True))
    reader = module.FlowReader(str(source), include_udp=True)
    actual, stats = _collect_native_flows(reader)
    assert actual == expected and stats == expected_stats
    assert stats[:2] == (3, 3)
    assert reader.truncated_tail_offset == offset
    assert actual[0][5] == "Exporter Shutdown"

    options = pc.PcapOptions()
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert output.exists()
    with pc._read_db(output) as connection:
        capture = json.loads(
            connection.execute("SELECT json FROM capture_stats").fetchone()[0]
        )
    assert capture["truncated_tail_offset"] == offset
    assert capture["packet_count"] == 3 and capture["flow_count"] == 1
    frames_reader = module.FrameReader(str(source))
    assert [r[0] for r in frames_reader.read_selected([0, 1, 2])] == [0, 1, 2]
    with pytest.raises(RuntimeError):
        frames_reader.read_selected([3])
    # The packet API still rejects truncated EOF.
    packet_reader = module.PcapReader(str(source))
    with pytest.raises(RuntimeError):
        while packet_reader.read_batch(2):
            pass


def test_real_native_flow_truncated_pcapng(tmp_path):
    _native_module()
    module = pc._load_darkflow_flow_native()
    source = _pcapng(tmp_path / "tail.pcapng")
    data = source.read_bytes()
    last_size = struct.unpack("<I", data[-4:])[0]
    offset = len(data) - last_size
    clean = tmp_path / "clean.pcapng"
    clean.write_bytes(data[:offset])
    source.write_bytes(data[:-3])
    expected, expected_stats = _collect_native_flows(module.FlowReader(str(clean), include_udp=True))
    reader = module.FlowReader(str(source), include_udp=True)
    actual, stats = _collect_native_flows(reader)
    assert actual == expected and stats == expected_stats
    assert reader.truncated_tail_offset == offset


def test_real_native_flow_corrupt_record_still_fatal(tmp_path):
    _native_module()
    source = _pcap(tmp_path / "corrupt.pcap", _frames()[:3])
    data = bytearray(source.read_bytes())
    # The first complete record's nanosecond fraction is invalid.
    struct.pack_into("<I", data, 24 + 4, 1_000_000_000)
    source.write_bytes(data)
    options = pc.PcapOptions()
    output = tmp_path / "raw.sqlite3"
    with pytest.raises(RuntimeError, match="timestamp fraction out of range"):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists()


def test_native_corrupt_middle_file_isolated(tmp_path, monkeypatch):
    raw = np.zeros((15, 1), dtype="<f8")
    flow = (0, 6, 1, 100, 100, "Exporter Shutdown", raw.tobytes(), b"\x28", bytes(8))
    names = ["a.pcap", "b.pcap", "c.pcap"]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    sources = [{"path": name, "label": 0, **pc._stat(tmp_path / name)} for name in names]
    calls = []

    class Reader:
        def __init__(self, path):
            self.bad = path.name == "b.pcap"
            self.calls = 0
            calls.append(path.name)

        def read_batch(self):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("corrupt record at offset 80965912: longer than 1048576 bytes")
            # A finalized flow has already been inserted before the bad read.
            return [flow], (1, 1, 100_000, 100_000, 0, 0), not self.bad

    monkeypatch.setattr(pc, "_native_flow_reader", lambda path, options: Reader(path))
    options = pc.PcapOptions(fallback_backend="none")
    cache = tmp_path / "cache"
    ready, errors = pc._collect_raw_sources(tmp_path, sources, cache, options)
    assert [source["path"] for source, _ in ready] == ["a.pcap", "c.pcap"]
    assert calls == names
    assert len(errors) == 1 and errors[0]["path"] == "b.pcap"
    assert "80965912" in errors[0]["error"]
    assert errors[0]["offset"] == 80965912
    assert len(list(cache.rglob("*.sqlite3"))) == 2
    assert not list(cache.rglob("*.tmp"))
    assert (tmp_path / "b.pcap").read_bytes() == b"b.pcap"
    report = json.loads(pc._pcap_error_report_path(tmp_path, cache, options).read_text())
    assert report["skipped_pcaps"] == errors and report["successful_count"] == 2
    selected, counts = pc._select_flows(ready, 0, 1, 2026)
    assert counts == {0: 2}
    assert [ref[2] for ref in selected[0]] == ["a.pcap", "c.pcap"]
    # Old successful raw caches are reused; failed sources are retried.
    pc._collect_raw_sources(tmp_path, sources, cache, options)
    assert calls == [*names, "b.pcap"]


def test_old_recovered_tail_cache_is_accepted_as_valid_prefix(tmp_path, monkeypatch):
    raw = np.zeros((15, 1), dtype="<f8")
    flow = (0, 6, 1, 100, 100, "Exporter Shutdown", raw.tobytes(), b"\x28", bytes(8))
    reader = SimpleNamespace(read_batch=lambda: ([flow], (1, 1, 100_000, 100_000, 0, 0), True))
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: reader)
    source = tmp_path / "old.pcap"
    source.write_bytes(b"old")
    entry = {"path": source.name, **pc._stat(source)}
    options = pc.PcapOptions()
    cache = tmp_path / "cache"
    db = pc._raw_cache(tmp_path, entry, cache, options)
    import sqlite3
    with sqlite3.connect(db) as conn:
        stats = json.loads(conn.execute("SELECT json FROM capture_stats").fetchone()[0])
        stats["truncated_tail_offset"] = 94
        conn.execute("UPDATE capture_stats SET json=?", (json.dumps(stats),))
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: pytest.fail("old raw cache reparsed"))
    ready, errors = pc._collect_raw_sources(tmp_path, [entry], cache, options)
    assert len(ready) == 1 and not errors
    report = json.loads(pc._pcap_error_report_path(tmp_path, cache, options).read_text())
    assert report["skipped_count"] == 0 and report["successful_count"] == 1
    assert db.exists()  # No automatic deletion of previous caches.


@pytest.mark.parametrize("message", ["flow reader lock poisoned", "read failed at offset 24: I/O error", "Incompatible darkflow_native ABI/schema", "cannot read the header of test.pcap: ReadError"])
def test_non_format_native_errors_propagate(message):
    def fail():
        raise RuntimeError(message)
    with pytest.raises(RuntimeError) as error:
        pc._read_native_capture("test.pcap", fail)
    assert not isinstance(error.value, pc.PcapReadError)


def test_native_reused_tuple_has_independent_generations_and_pcaps(tmp_path, caplog):
    """A new SYN stays in a live flow; expiry allows a fresh instance."""
    _native_module()
    module = pc._load_darkflow_flow_native()
    frames = []
    for isn in (100, 900, 1900):
        frames += [
            _tcp(flags=2, seq=isn), _tcp(flags=2, seq=isn),
            _tcp(reverse=True, flags=0x12, seq=isn + 10, ack=isn + 1),
            _tcp(flags=0x10, seq=isn + 1),
            _tcp(flags=0x18, seq=isn + 1),
        ]
    # Third instance starts after active expiry, with a genuinely new ISN.
    timed = [(i * 1_000_000, frame) for i, frame in enumerate(frames[:10])]
    timed += [(300_000_000_000 + i * 1_000_000, frame)
              for i, frame in enumerate(frames[10:])]
    options = pc.PcapOptions(packet_limit=5)
    sources = []
    for name in ("a.pcap", "b.pcap"):
        path = _pcap(tmp_path / name, timed)
        flows, stats = _collect_native_flows(module.FlowReader(str(path), idle_timeout=5, active_timeout=120, packet_limit=5))
        assert [f[:3] for f in flows] == [(0, 6, 10), (10, 6, 5)]
        assert [f[5] for f in flows] == ["Active Timeout", "Exporter Shutdown"]
        assert stats[:2] == (15, 15)
        assert [np.frombuffer(f[8], dtype="<u8").tolist() for f in flows] == [list(range(i,i+5)) for i in (0,10)]
        sources.append({"path": name, "label": 1, **pc._stat(path)})
    # Bypass file deduplication for the deliberate identical test captures.
    ready, errors = pc._collect_raw_sources(tmp_path, sources, tmp_path / "cache", options)
    assert not errors
    with caplog.at_level("INFO"):
        selected, counts = pc._select_flows(ready, 0, 5, 2026)
    assert counts == {1: 4}
    assert len({(db, fid) for db, fid, _ in selected[1]}) == 4
    assert "Active Timeout" in caplog.text
    assert "[PCAP FILE FLOW DISTRIBUTION]" in caplog.text


def test_corrupt_capture_retries_only_that_file_with_scapy(tmp_path, monkeypatch, caplog):
    # Two healthy captures intentionally share local flow ID zero.
    names = ["a.pcap", "b.pcap", "c.pcap"]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    sources = [{"path": name, "label": 1, **pc._stat(tmp_path / name)} for name in names]
    raw = np.zeros((15, 5), dtype="<f8")
    flow = (0, 6, 5, 100, 100, "Exporter Shutdown", raw.tobytes(), b"\x28" * 5,
            np.arange(5, dtype="<u8").tobytes())
    calls = []

    class Reader:
        def __init__(self, path):
            self.path = path
            self.calls = 0
            calls.append((path.name, "darkflow"))
        def read_batch(self):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("corrupt record at offset 80965912: longer than 1048576 bytes")
            return [flow], (5, 5, 100_000, 100_000, 0, 0), self.path.name != "b.pcap"

    def scapy_packets(path, capture, *, parser_backend, **kwargs):
        assert (path.name, parser_backend) == ("b.pcap", "scapy")
        calls.append((path.name, "scapy"))
        for i in range(5):
            record = pc.PacketRecord(time_ns=i * 1000, version=4, protocol=6,
                src="10.0.0.1", dst="10.0.0.2", sport=12345, dport=443,
                length=40, flags=16, sequence=i, window=100, ttl=64, df=0, mf=0)
            pc._update_capture_stats(capture, record.time_ns)
            yield record

    monkeypatch.setattr(pc, "_native_flow_reader", lambda path, options: Reader(path))
    monkeypatch.setattr(pc, "_iter_packet_records", scapy_packets)
    options = pc.PcapOptions()
    with caplog.at_level("INFO"):
        ready, errors = pc._collect_raw_sources(tmp_path, sources, tmp_path / "cache", options)
        selected, counts = pc._select_flows(ready, 0, 5, 2026)
    assert calls == [("a.pcap", "darkflow"), ("b.pcap", "darkflow"), ("b.pcap", "scapy"), ("c.pcap", "darkflow")]
    assert not errors and counts == {1: 3}
    assert [source["_effective_flow_mode"] for source, _ in ready] == ["darkflow"] * 3
    assert [fid for _, fid, _ in selected[1]] == [0, 0, 0]
    assert len({db for db, _, _ in selected[1]}) == 3
    assert len(list((tmp_path / "cache").rglob("*.sqlite3"))) == 3
    assert not list((tmp_path / "cache").rglob("*.tmp"))
    assert "[PCAP FALLBACK] b.pcap" in caplog.text
    assert "[PCAP FLOW DISTRIBUTION]" in caplog.text


def test_view_hash_logs_actual_identity_on_every_call(caplog, tmp_path):
    with caplog.at_level("INFO"):
        for _ in range(2):
            pc.log_pcap_view_hash("a" * 64, "tcub", "maml/train-test", tmp_path / "cache.npz")
    assert caplog.text.count("[PCAP VIEW HASH] hash=" + "a" * 64) == 2


def test_native_default_long_connection_bounded_and_packet_conservation(tmp_path):
    _native_module()
    source = _pcap(tmp_path / "long.pcap", [(t * 1_000_000_000, _tcp(flags=16)) for t in range(301)])
    reader = pc._native_flow_reader(source, pc.PcapOptions(packet_limit=5))
    flows, stats = _collect_native_flows(reader)
    assert [f[:3] for f in flows] == [(0, 6, 121), (121, 6, 121), (242, 6, 59)]
    assert [f[5] for f in flows] == ["Active Timeout", "Active Timeout", "Exporter Shutdown"]
    assert stats[:2] == (301, 301)
    assert [len(f[8]) // 8 for f in flows] == [5, 5, 5]
    uncapped, _ = _collect_native_flows(pc._native_flow_reader(source, pc.PcapOptions(packet_limit=301)))
    assert [f[:6] for f in flows] == [f[:6] for f in uncapped]

def test_native_synack_stays_live_and_whole_second_timeout(tmp_path):
    _native_module()
    module = pc._load_darkflow_flow_native()
    path = _pcap(tmp_path / "synack.pcap", [
        (0, _tcp(flags=2, seq=10)),
        (1_000, _tcp(reverse=True, flags=0x12, seq=100, ack=11)),
        (2_000, _tcp(reverse=True, flags=0x12, seq=100, ack=11)),
        (3_000, _tcp(reverse=True, flags=0x12, seq=200, ack=21)),
        (4_000, _tcp(flags=2, seq=20)),
        (5_000, _tcp(flags=16, seq=21)),
        (1_000_006_000, _tcp(flags=16, seq=21)),
    ])
    flows, stats = _collect_native_flows(module.FlowReader(str(path), idle_timeout=1, active_timeout=100))
    assert [f[:3] for f in flows] == [(0, 6, 7)]
    assert [f[5] for f in flows] == ["Exporter Shutdown"]
    assert stats[:2] == (7, 7)


def _cache_test_flow(fid, value, cause="Exporter Shutdown"):
    raw = np.zeros((pc.LEN_FEATURES, 5), dtype="<f8")
    raw[0] = 1
    raw[1] = value
    raw[2] = np.arange(5)
    return (fid, 6, 5, 100, 104, cause, raw.tobytes(), b"\x28" * 5,
            np.arange(fid, fid + 5, dtype="<u8").tobytes())


def test_native_cache_generation_identity_across_batches_and_pcaps(tmp_path, monkeypatch):
    # The binding contract supplies first-record IDs, not the five-tuple.
    # Export out of ordinal order and include an empty non-final batch.
    flows = [_cache_test_flow(5, 120), _cache_test_flow(0, 80, "Active Timeout")]

    class Reader:
        def __init__(self):
            self.batches = iter([
                ([], (5, 5, 100_000, 104_000, 0, 0), False),
                ([flows[0]], (10, 10, 100_000, 104_000, 0, 0), False),
                ([flows[1]], (10, 10, 100_000, 104_000, 0, 0), True),
            ])
        def read_batch(self):
            return next(self.batches)

    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    sources = []
    for name in ("a.pcap", "b.pcap"):
        path = tmp_path / name
        path.write_bytes(b"identical capture")
        sources.append({"path": name, "label": 1, **pc._stat(path)})
    options = pc.PcapOptions(packet_limit=5)
    ready, errors = pc._collect_raw_sources(tmp_path, sources, tmp_path / "cache", options)
    assert not errors and len({db for _, db in ready}) == 2
    for _, db in ready:
        with pc._read_db(db) as conn:
            for table in ("flows", "flow_stats", "native_flow_meta"):
                assert conn.execute(f"SELECT id FROM {table} ORDER BY id").fetchall() == [(0,), (5,)]
            assert conn.execute("SELECT SUM(packet_count) FROM flow_stats").fetchone()[0] == 10
        assert pc._load_sequence(db, 0)[1].tolist() == [80] * 5
        assert pc._load_sequence(db, 5)[1].tolist() == [120] * 5
    selected, counts = pc._select_flows(ready, 0, 5, 2026)
    assert counts == {1: 4}
    aug = SimpleNamespace(target_seq_len=5, simulation_seeds=(1, 1),
                          simulate_nagle=False, simulate_packet_shift=False,
                          simulate_packet_loss=False, simulate_packet_duplication=False)
    arrays, provenance, _ = pc._build_arrays(selected, aug, None)
    assert len(arrays[1]) == 4
    assert len(set(provenance["base_id_1"].tolist())) == 4


def test_native_cache_duplicate_instance_id_fails_without_overwriting(tmp_path, monkeypatch):
    import sqlite3

    class Reader:
        def __init__(self):
            self.batches = iter([
                ([_cache_test_flow(0, 80)], (5, 5, 100_000, 104_000, 0, 0), False),
                ([_cache_test_flow(0, 120)], (10, 10, 100_000, 104_000, 0, 0), True),
            ])
        def read_batch(self):
            return next(self.batches)

    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    source = tmp_path / "a.pcap"
    source.write_bytes(b"capture")
    options = pc.PcapOptions(packet_limit=5)
    output = tmp_path / "raw.sqlite3"
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed: flows.id"):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists() and not list(tmp_path.glob("*.tmp"))


def test_native_reopen_policy_matches_scapy_after_active_timeout(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    frames = [(0, _tcp(flags=2, seq=100)),
              (1_000_000_000, _tcp(reverse=True, flags=18, seq=500, ack=101))]
    frames += [(i * 1_000_000_000, _tcp(flags=16)) for i in range(2, 125)]
    frames += [(125_000_000_000, _tcp(flags=2, seq=100)),
               (126_000_000_000, _tcp(reverse=True, flags=18, seq=500, ack=101)),
               (127_000_000_000, _tcp(flags=4)),
               (128_000_000_000, _tcp(flags=2, seq=200)),
               (129_000_000_000, _tcp(reverse=True, flags=18, seq=600, ack=201)),
               (130_000_000_000, _tcp(flags=16))]
    source = _pcap(tmp_path / "reopen.pcap", frames)
    outputs = []
    for backend in ("darkflow", "scapy"):
        options = pc.PcapOptions(parser_backend=backend, packet_limit=3)
        output = tmp_path / f"{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        with pc._read_db(output) as db:
            assert db.execute("SELECT * FROM flow_stats ORDER BY id").fetchall() == [
                (0, 121, 120_000_000_000, 6), (121, 7, 6_000_000_000, 6), (128, 3, 2_000_000_000, 6)]
            capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
            assert capture["accepted_packet_count"] == 131
            assert capture["discarded_continuation_packet_count"] == 0
            assert capture["decoded_transport_packet_count"] == 131
        outputs.append(output)
    for fid in (0, 121, 128):
        np.testing.assert_array_equal(pc._load_sequence(outputs[0], fid), pc._load_sequence(outputs[1], fid))


def test_native_cache_counts_nontransport_records_separately(tmp_path, monkeypatch):
    class Reader:
        def read_batch(self):
            return ([_cache_test_flow(0, 80)], (12, 5, 100_000, 104_000, 0, 0), True)
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    source = tmp_path / "capture.pcap"
    source.write_bytes(b"capture")
    options = pc.PcapOptions(packet_limit=5)
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))
    with pc._read_db(output) as db:
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
        assert capture["accepted_packet_count"] == 5
        assert capture["decoded_transport_packet_count"] == 5
        assert capture["discarded_continuation_packet_count"] == 0
        assert db.execute("SELECT id,packet_count FROM flow_stats").fetchall() == [(0, 5)]


def test_native_cache_different_ids_cannot_share_retained_packet(tmp_path, monkeypatch):
    import sqlite3
    class Reader:
        def __init__(self):
            self.batches = iter([
                ([_cache_test_flow(0, 80)], (5, 5, 100_000, 104_000, 0, 0), False),
                ([_cache_test_flow(3, 120)], (10, 10, 100_000, 104_000, 0, 0), True),
            ])
        def read_batch(self):
            return next(self.batches)
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    source = tmp_path / "capture.pcap"
    source.write_bytes(b"capture")
    options = pc.PcapOptions(packet_limit=5)
    output = tmp_path / "raw.sqlite3"
    with pytest.raises(sqlite3.IntegrityError, match="native_prefix_ordinals.ordinal"):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists()


def test_native_tcp_and_udp_idle_expiry_matches_scapy(tmp_path):
    _native_module()
    frames = [(0, _tcp(flags=2, seq=100)),
              (1, _tcp(reverse=True, flags=18, seq=500, ack=101)),
              (2, _udp()), (8, _udp()),
              (62, _tcp(flags=16)), (63, _tcp(flags=16)),
              (64, _tcp(flags=16)), (119, _tcp(flags=16)),
              (121, _tcp(flags=16)), (122, _tcp(flags=16))]
    source = _pcap(tmp_path / "chat-gap.pcap", [(t * 10**9, frame) for t, frame in frames])
    reader = pc._native_flow_reader(source, pc.PcapOptions(idle_timeout=5, include_udp=True))
    flows, stats = _collect_native_flows(reader)
    assert sorted(f[:3] for f in flows) == [(0, 6, 2), (2, 17, 1), (3, 17, 1), (4, 6, 3), (7, 6, 3)]
    assert {f[0]: f[5] for f in flows} == {0: "Idle Timeout", 2: "Idle Timeout", 3: "Idle Timeout", 4: "Idle Timeout", 7: "Exporter Shutdown"}
    assert stats[:2] == (10, 10)
    tcp = next(f for f in flows if f[0] == 0)
    assert np.frombuffer(tcp[8], dtype="<u8").tolist() == [0, 1]
    pytest.importorskip("scapy.all")
    for backend in ("scapy", "darkflow"):
        options = pc.PcapOptions(parser_backend=backend, idle_timeout=5, include_udp=True)
        output = tmp_path / f"{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        with pc._read_db(output) as db:
            assert db.execute("SELECT id,packet_count,protocol FROM flow_stats ORDER BY id").fetchall() == [(0, 2, 6), (2, 1, 17), (3, 1, 17), (4, 3, 6), (7, 3, 6)]
            capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
            assert capture["discarded_continuation_packet_count"] == 0
        for flow in flows:
            np.testing.assert_array_equal(pc._load_sequence(output, flow[0]), _flow_matrix(flow))


def test_native_scapy_whole_second_boundary_and_nontransport_sweep(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    ns = 10**9
    arp = b"\0" * 12 + b"\x08\x06" + b"\0" * 28
    frames = [(0, _tcp(flags=2, seq=100)),
              (ns // 2, _tcp(flags=2, seq=200)),
              (6 * ns + ns // 2 - 1000, _tcp(flags=16)),
              (12 * ns + ns // 2 - 1000, _tcp(flags=16)),
              (20 * ns, arp),  # Sweep even though no transport flow is updated.
              (13 * ns, _tcp(reverse=True, flags=16)),  # Regressing timestamp.
              (13 * ns + 1000, _tcp(flags=4)),
              (13 * ns + 2000, _tcp(flags=16))]
    source = _pcap(tmp_path / "boundary.pcap", frames)
    expected = [(0, 3, 6_499_999_000, 6), (3, 1, 0, 6),
                (5, 2, 1000, 6), (7, 1, 0, 6)]
    native_flows, stats = _collect_native_flows(pc._native_flow_reader(source, pc.PcapOptions(idle_timeout=5)))
    assert stats[:2] == (8, 7)
    assert [f[5] for f in native_flows] == ["Idle Timeout", "Idle Timeout", "TCP Reset", "Exporter Shutdown"]
    assert [np.frombuffer(f[8], dtype="<u8").tolist() for f in native_flows] == [[0, 1, 2], [3], [5, 6], [7]]
    for backend in ("darkflow", "scapy"):
        options = pc.PcapOptions(parser_backend=backend, idle_timeout=5)
        output = tmp_path / f"{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        with pc._read_db(output) as db:
            assert db.execute("SELECT * FROM flow_stats ORDER BY id").fetchall() == expected
        for flow in native_flows:
            np.testing.assert_array_equal(pc._load_sequence(output, flow[0]), _flow_matrix(flow))


def test_native_scapy_active_timeout_boundary_matches(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    ns = 10**9
    frames = [
        (0, _tcp(flags=2, seq=100)),
        (120 * ns, _tcp(flags=16, seq=101)),  # strict >: still same flow
        (121 * ns, _tcp(flags=16, seq=102)),  # 121s: active timeout expires
    ]
    source = _pcap(tmp_path / "active-timeout.pcap", frames)
    native_flows, _ = _collect_native_flows(
        pc._native_flow_reader(
            source, pc.PcapOptions(active_timeout=120, idle_timeout=1000)
        )
    )
    assert [(flow[0], flow[1], flow[2]) for flow in native_flows] == [
        (0, 2, 6), (2, 1, 6)
    ]

    for backend in ("scapy", "darkflow"):
        options = pc.PcapOptions(
            parser_backend=backend, active_timeout=120, idle_timeout=1000
        )
        output = tmp_path / f"active-{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        with pc._read_db(output) as db:
            assert db.execute(
                "SELECT id,packet_count,protocol FROM flow_stats ORDER BY id"
            ).fetchall() == [(0, 2, 6), (2, 1, 6)]
        for flow in native_flows:
            np.testing.assert_array_equal(
                pc._load_sequence(output, flow[0]), _flow_matrix(flow)
            )
        def encode(flow, raw, prefix, lengths, times):
            return [bytes(packet) for packet in prefix]
        assert pc._replay_selected_flows(source, output, {0, 3, 5, 7}, encode) == {
            0: [frames[i][1] for i in (0, 1, 2)], 3: [frames[3][1]],
            5: [frames[i][1] for i in (5, 6)], 7: [frames[7][1]],
        }


def test_native_cache_rejects_stale_continuation_discarder(tmp_path, monkeypatch):
    class Reader:
        discarded_continuation_packet_count = 7
        def read_batch(self):
            return ([_cache_test_flow(0, 80)], (12, 5, 100_000, 104_000, 0, 0), True)
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *args: Reader())
    source = tmp_path / "capture.pcap"
    source.write_bytes(b"capture")
    options = pc.PcapOptions(packet_limit=5)
    output = tmp_path / "raw.sqlite3"
    with pytest.raises(pc.DarkFlowUnavailableError, match="discarded continuations"):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists()


@pytest.mark.parametrize("protocol", [6, 17])
def test_default_30_second_idle_boundary_native_scapy(tmp_path, protocol):
    _native_module()
    pytest.importorskip("scapy.all")
    frame = _tcp(flags=16) if protocol == 6 else _udp()
    source = _pcap(tmp_path / "idle30.pcap", [
        (t, frame) for t in (0, 30_000_000_000, 60_999_999_000, 91_999_999_000)
    ])
    for backend in ("darkflow", "scapy"):
        options = pc.PcapOptions(parser_backend=backend, include_udp=(protocol == 17))
        output = tmp_path / f"{backend}.sqlite3"
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
        with pc._read_db(output) as db:
            assert db.execute("SELECT id,packet_count,duration_ns,protocol FROM flow_stats ORDER BY id").fetchall() == [
                (0, 3, 60_999_999_000, protocol), (3, 1, 0, protocol)
            ]


def test_native_sequence_time_matches_original_frame_timestamps(tmp_path):
    module = _native_module()
    # Include a non-monotonic timestamp and nonzero sub-microsecond fractions.
    offsets = [10_900, 30_100, 20_800, 70_900]
    path = _pcap(tmp_path / 'raw-time.pcap', [(t, _tcp(flags=16)) for t in offsets])
    flows, _ = _collect_native_flows(module.FlowReader(str(path), include_udp=True))
    assert len(flows) == 1
    flow = flows[0]
    frames = module.FrameReader(str(path)).read_selected(list(range(4)))
    stamps = [record[1] for record in frames]
    assert stamps == [1_700_000_000_000_000_000 + t for t in offsets]
    expected = np.asarray([t // 1000 - stamps[0] // 1000 for t in stamps])
    np.testing.assert_array_equal(_flow_matrix(flow)[2], expected)
    np.testing.assert_array_equal(expected, [0, 20, 10, 60])
    options = pc.PcapOptions()
    db = tmp_path / 'raw.sqlite3'
    pc._extract_to_sqlite(path, db, options, _identity(path, options))
    np.testing.assert_array_equal(pc._load_sequence(db, flow[0])[2], expected)
    np.testing.assert_array_equal(pc.packet_iat_us(pc._sequence_for_view(_flow_matrix(flow))[2]), [0, 10, 10, 40])
