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


def _tcp(reverse=False, flags=0x12, df=True, mf=False, options=False):
    src, dst = b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02"
    sport, dport = 12345, 443
    if reverse:
        src, dst, sport, dport = dst, src, dport, sport
    tcp_options = b"\x01\x01\x01\x01" if options else b""
    transport = struct.pack(
        "!HHIIBBHHH", sport, dport, 10, 0,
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
            out.write(struct.pack("<IIII", 1_700_000_000, ns, len(frame), len(frame)))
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


def test_native_adapter_and_cache_without_compiler(tmp_path, monkeypatch):
    """Exercise the real Python path using the documented native batch ABI."""
    calls = []
    raw_row = [1, 42, 0, 123, 1, 0, 0, 1, 1, 0, 0, 0, 64, 1, 0]

    class Reader:
        def __init__(self, path, **kwargs):
            calls.append((path, kwargs))
            self.done = False

        def read_batch(self):
            if self.done:
                return []
            self.done = True
            return [(10, (4, 6, "a", "b", 1, 2, 25, 0, 40, raw_row), None),
                    (410, (4, 6, "b", "a", 2, 1, 25, 0, 40, raw_row), None),
                    (20, None, None)]

    module = SimpleNamespace(API_VERSION=1, FEATURE_NAMES=pc.FEATURE_NAMES, PcapReader=Reader)
    monkeypatch.setitem(sys.modules, "darkflow_native", module)
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"fake capture")
    inventory = {"path": source.name, **pc._stat(source)}
    options = pc.PcapOptions()
    output = pc._raw_cache(tmp_path, inventory, tmp_path / "cache", options)
    row = pc._load_sequence(output, 0)
    assert row.shape == (15, 2)
    np.testing.assert_array_equal(row[0], [1, -1])
    np.testing.assert_allclose(row[2], [0, 0.4])
    np.testing.assert_array_equal(row[3:], np.repeat(np.array(raw_row[3:])[:, None], 2, axis=1))
    with pc._read_db(output) as db:
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
    assert capture["packet_count"] == 3 and capture["accepted_packet_count"] == 2
    assert capture["timestamp_regressions"] == 1
    assert pc._load_tcp_headers(output, 0).tolist() == [40, 40]
    assert len(calls) == 1 and calls[0][1]["with_native"] is False
    monkeypatch.setattr(pc, "_load_darkflow_native", lambda: pytest.fail("cache hit imported native"))
    assert pc._raw_cache(tmp_path, inventory, tmp_path / "cache", options) == output
    assert pc._raw_parse_options(options) != pc._raw_parse_options(dataclasses.replace(options, parser_backend="scapy"))


def test_incompatible_binding_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "darkflow_native", SimpleNamespace(API_VERSION=0))
    with pytest.raises(RuntimeError, match="ABI/schema"):
        pc._load_darkflow_native()


@pytest.mark.parametrize("writer", [_pcap, _pcapng])
def test_native_pcap_raw_cache(tmp_path, writer):
    module = _native_module()
    source = writer(tmp_path / "chat.pcap")
    assert tuple(module.FEATURE_NAMES) == pc.FEATURE_NAMES
    reader = module.PcapReader(str(source))
    # Multiple calls on a single read buffer must not skip frames.
    records = []
    while batch := reader.read_batch(2):
        records.extend(batch)
    assert len(records) == 6 and all(row[2] is None for row in records)
    assert records[1][0] - records[0][0] == 400
    assert records[5][1] is None
    options = pc.PcapOptions(packet_limit=3)
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))
    with pc._read_db(output) as db:
        assert db.execute("SELECT id,packet_count,duration_ns,protocol FROM flow_stats ORDER BY id").fetchall() == [(0, 4, 1200, 6), (1, 1, 0, 17)]
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
    assert capture["packet_count"] == 6 and capture["accepted_packet_count"] == 5
    assert capture["timestamp_regressions"] == 1
    seq = pc._load_sequence(output, 0)
    np.testing.assert_array_equal(seq[:, 0], [1, 40, 0, 4096, 0, 1, 0, 0, 0, 0, 0, 0, 64, 1, 0])
    np.testing.assert_array_equal(seq[:, 1], [-1, 44, 0.4, 4096, 1, 0, 0, 0, 1, 0, 1, 1, 64, 1, 0])
    np.testing.assert_allclose(seq[2], [0, 0.4, 0.4])
    assert pc._load_tcp_headers(output, 0).tolist() == [40, 44, 40]
    # Prefix cap does not truncate full flow statistics; UDP fields are zero.
    np.testing.assert_array_equal(pc._load_sequence(output, 1)[:, 0], [1, 28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 55, 0, 0])
    tcp_only = list(pc._iter_packet_records(source, include_udp=False))
    assert len(tcp_only) == 4 and tcp_only[-1].mf == 1 and tcp_only[-1].tcp_header_bytes == 0


def test_native_replay_same_partition(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    source = _pcap(tmp_path / "chat.pcap")
    options = pc.PcapOptions(packet_limit=2)
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))
    def encode(flow, raw, prefix, lengths, times):
        assert len(prefix) == flow.full_n
        assert bytes(prefix[0]) == _frames()[0][1]
        assert lengths == [54, 58]
        assert int((times[1] - times[0]) * 1_000_000_000) == 400
        return raw.shape
    assert pc._replay_selected_flows(source, output, {0}, encode) == {0: (15, 2)}


def test_native_bad_capture_not_published(tmp_path):
    _native_module()
    source = _pcap(tmp_path / "chat.pcap")
    source.write_bytes(source.read_bytes()[:-3])
    options = pc.PcapOptions()
    output = tmp_path / "raw.sqlite3"
    with pytest.raises(RuntimeError):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists()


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
    for fid in (0, 1):
        np.testing.assert_array_equal(pc._load_sequence(outputs[0], fid), pc._load_sequence(outputs[1], fid))
        np.testing.assert_array_equal(pc._load_tcp_headers(outputs[0], fid), pc._load_tcp_headers(outputs[1], fid))
