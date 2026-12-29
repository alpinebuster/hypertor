"""Native DarkFlow binding and RustiFlow-flow-contract integration tests.

Set DARKFLOW_REQUIRE_NATIVE=1 in CI after installing the extension to make a
missing/incompatible binding a hard failure instead of skipping these tests.
"""
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from hypertor.core import pcap_cache as pc


def _native_module():
    if os.environ.get("DARKFLOW_REQUIRE_NATIVE") == "1":
        return pc._load_darkflow_native()
    return pytest.importorskip("darkflow_native")


def _tcp(
    reverse=False, flags=0x12, df=True, mf=False, options=False, seq=10, ack=0
):
    src, dst = b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02"
    sport, dport = 12345, 443
    if reverse:
        src, dst, sport, dport = dst, src, dport, sport
    tcp_options = b"\x01\x01\x01\x01" if options else b""
    transport = struct.pack(
        "!HHIIBBHHH",
        sport,
        dport,
        seq,
        ack,
        (5 + len(tcp_options) // 4) << 4,
        flags,
        4096,
        0,
        0,
    ) + tcp_options
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        20 + len(transport),
        0,
        (0x4000 if df else 0) | (0x2000 if mf else 0),
        64,
        6,
        0,
        src,
        dst,
    )
    return b"\0" * 12 + b"\x08\x00" + ip + transport


def _udp():
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        28,
        0,
        0,
        55,
        17,
        0,
        b"\x0a\x00\x00\x01",
        b"\x0a\x00\x00\x02",
    )
    return b"\0" * 12 + b"\x08\x00" + ip + struct.pack("!HHHH", 12346, 53, 8, 0)


def _icmp4(reverse=False):
    src, dst = b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02"
    if reverse:
        src, dst = dst, src
    ip = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 28, 0, 0, 64, 1, 0, src, dst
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
        (200, _tcp(flags=0x10)),
        (1200, _tcp(flags=4, df=False, mf=True)),
        (1400, _udp()),
        (1600, b"\0" * 12 + b"\x08\x06" + b"\0" * 28),
    ]


def _pcap(path, frames=None, linktype=1):
    frames = _frames() if frames is None else frames
    with path.open("wb") as out:
        out.write(struct.pack("<IHHIIII", 0xA1B23C4D, 2, 4, 0, 0, 65535, linktype))
        for ns, frame in frames:
            out.write(
                struct.pack(
                    "<IIII",
                    1_700_000_000 + ns // 1_000_000_000,
                    ns % 1_000_000_000,
                    len(frame),
                    len(frame),
                )
            )
            out.write(frame)
    return path


def _ng_block(kind, body):
    body += b"\0" * (-len(body) % 4)
    size = len(body) + 12
    return struct.pack("<II", kind, size) + body + struct.pack("<I", size)


def _pcapng(path):
    with path.open("wb") as out:
        out.write(
            _ng_block(
                0x0A0D0D0A,
                struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1),
            )
        )
        # Ethernet and raw-IP interfaces; RustiFlow's decoder only accepts
        # Ethernet/SLL, so the raw-IP record is deliberately not decoded.
        for link in (1, 101):
            opts = struct.pack("<HHB3xHH", 9, 1, 9, 0, 0)
            out.write(_ng_block(1, struct.pack("<HHI", link, 0, 65535) + opts))
        for index, (ns, frame) in enumerate(_frames()):
            iface = 1 if index == 1 else 0
            if iface:
                frame = frame[14:]
            ticks = 1_700_000_000_000_000_000 + ns
            out.write(
                _ng_block(
                    6,
                    struct.pack(
                        "<IIIII",
                        iface,
                        ticks >> 32,
                        ticks & 0xFFFFFFFF,
                        len(frame),
                        len(frame),
                    )
                    + frame,
                )
            )
    return path


def _identity(source, options):
    return pc._raw_cache_identity(
        source.parent, {"path": source.name, **pc._stat(source)}, options
    )


def _collect(reader):
    flows = []
    stats = None
    done = False
    while not done:
        batch, stats, done = reader.read_batch(1024)
        flows.extend(batch)
    return flows, stats


def _feature_matrix(flow):
    n = min(int(flow[3]), 4096)
    return np.frombuffer(flow[7], dtype="<f8").reshape(15, n)


def test_binding_exposes_only_flow_and_frame_readers():
    module = _native_module()
    assert module.API_VERSION == pc.DARKFLOW_API_VERSION
    assert module.FLOW_API_VERSION == pc.DARKFLOW_FLOW_API_VERSION
    assert list(module.FEATURE_NAMES) == pc.FEATURE_NAMES
    assert hasattr(module, "FlowReader")
    assert hasattr(module, "FrameReader")
    assert not hasattr(module, "PcapReader")


def test_flowreader_uses_rustiflow_decoder_and_exports_sequence_endpoints(tmp_path):
    module = _native_module()
    source = _pcap(tmp_path / "flow.pcap")
    reader = module.FlowReader(str(source), include_udp=False, packet_limit=8)
    flows, stats = _collect(reader)

    assert len(flows) == 1
    flow = flows[0]
    assert len(flow) == 10
    (
        flow_id,
        protocol,
        endpoints,
        full_n,
        first_us,
        last_us,
        _cause,
        feature_bytes,
        header_bytes,
        ordinal_bytes,
    ) = flow
    assert (flow_id, protocol, full_n) == (0, 6, 4)
    assert endpoints == ("10.0.0.1", 12345, "10.0.0.2", 443)
    assert last_us - first_us == 1  # 400ns/200ns are truncated to CLI microseconds
    assert stats[0] == 6
    assert stats[1] == 4
    matrix = np.frombuffer(feature_bytes, dtype="<f8").reshape(15, 4)
    np.testing.assert_array_equal(matrix[0], [1, -1, 1, 1])
    np.testing.assert_array_equal(matrix[2], [0, 0, 0, 1])
    assert list(header_bytes) == [40, 44, 40, 0]
    assert np.frombuffer(ordinal_bytes, dtype="<u8").tolist() == [0, 1, 2, 3]


def test_protocol_filter_and_frame_reader_return_original_capture_bytes(tmp_path):
    module = _native_module()
    frames = [
        (0, _tcp(flags=2)),
        (1000, _udp()),
        (2000, _icmp4()),
        (3000, _icmp6()),
    ]
    source = _pcap(tmp_path / "protocols.pcap", frames)

    tcp_flows, tcp_stats = _collect(
        module.FlowReader(str(source), include_udp=False, packet_limit=8)
    )
    all_flows, all_stats = _collect(
        module.FlowReader(str(source), include_udp=True, packet_limit=8)
    )
    assert sum(flow[3] for flow in tcp_flows) == 1
    assert sum(flow[3] for flow in all_flows) == 4
    assert tcp_stats[1] == 1
    assert all_stats[1] == 4

    frame_reader = module.FrameReader(str(source))
    selected = frame_reader.read_selected([0, 2, 3])
    assert [row[0] for row in selected] == [0, 2, 3]
    assert [row[2] for row in selected] == [1, 1, 1]
    assert [row[3] for row in selected] == [len(frames[i][1]) for i in (0, 2, 3)]
    assert [bytes(row[4]) for row in selected] == [frames[i][1] for i in (0, 2, 3)]
    with pytest.raises(RuntimeError):
        frame_reader.read_selected([1])


def test_byte_replay_uses_darkflow_ordinals_and_frame_reader(tmp_path):
    _native_module()
    pytest.importorskip("scapy.all")
    frames = _frames()
    source = _pcap(tmp_path / "byte-replay.pcap", frames)
    options = pc.PcapOptions(packet_limit=2, include_udp=True)
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))

    def encode(flow, raw, prefix, lengths, times):
        assert len(prefix) == flow.full_n == 4
        assert bytes(prefix[0]) == frames[0][1]
        assert lengths == [len(frames[0][1]), len(frames[1][1])]
        # Sequence timestamps are microsecond-based; raw-byte timestamps retain
        # the original nanosecond capture clock.
        assert abs((times[1] - times[0]) - 0.0000004) < 1e-12
        assert raw.shape == (15, 2)
        return raw.shape

    assert pc._replay_selected_flows(source, output, {0}, encode) == {0: (15, 2)}


def test_syn_retransmission_and_rst_reopen_match_basicflow_lifecycle(tmp_path):
    module = _native_module()
    frames = [
        (0, _tcp(flags=2, seq=10)),
        (1000, _tcp(flags=2, seq=10)),
        (2000, _tcp(reverse=True, flags=0x12, seq=20, ack=11)),
        (3000, _tcp(flags=0x10, seq=11, ack=21)),
        (4000, _tcp(flags=4, seq=11)),
        (5000, _tcp(flags=2, seq=100)),
        (6000, _tcp(flags=0x10, seq=101)),
    ]
    source = _pcap(tmp_path / "rst-reopen.pcap", frames)
    flows, _stats = _collect(
        module.FlowReader(str(source), include_udp=False, packet_limit=16)
    )
    assert [(flow[0], flow[3]) for flow in flows] == [(0, 5), (5, 2)]


def test_active_timeout_is_strict_and_starts_new_generation(tmp_path):
    module = _native_module()
    frames = [
        (0, _tcp(flags=2)),
        (120_000_000_000, _tcp(flags=0x10)),
        (121_000_000_000, _tcp(flags=0x10)),
        (121_000_001_000, _tcp(flags=4)),
    ]
    source = _pcap(tmp_path / "active-timeout.pcap", frames)
    flows, _stats = _collect(
        module.FlowReader(
            str(source), include_udp=False, idle_timeout=300, active_timeout=120
        )
    )
    assert [(flow[0], flow[3]) for flow in flows] == [(0, 2), (2, 2)]


def test_native_reader_recovers_truncated_tail_and_frame_reader_keeps_prefix(tmp_path):
    module = _native_module()
    frames = [(0, _tcp(flags=2)), (1000, _tcp(flags=0x10)), (2000, _tcp(flags=4))]
    clean = _pcap(tmp_path / "clean.pcap", frames)
    source = _pcap(tmp_path / "tail.pcap", [*frames, (3000, _udp())])
    offset = clean.stat().st_size
    source.write_bytes(source.read_bytes()[:-3])

    expected, expected_stats = _collect(module.FlowReader(str(clean), include_udp=True))
    reader = module.FlowReader(str(source), include_udp=True)
    actual, stats = _collect(reader)
    assert actual == expected
    assert stats == expected_stats
    assert reader.truncated_tail_offset == offset

    frame_reader = module.FrameReader(str(source))
    selected = frame_reader.read_selected([0, 1, 2])
    assert [row[0] for row in selected] == [0, 1, 2]


def test_corrupt_timestamp_fraction_is_fatal_and_cache_is_not_published(tmp_path):
    module = _native_module()
    source = _pcap(tmp_path / "corrupt.pcap", _frames()[:3])
    data = bytearray(source.read_bytes())
    struct.pack_into("<I", data, 24 + 4, 1_000_000_000)
    source.write_bytes(data)

    with pytest.raises(RuntimeError, match="timestamp fraction out of range"):
        _collect(module.FlowReader(str(source), include_udp=True))
    options = pc.PcapOptions()
    output = tmp_path / "raw.sqlite3"
    with pytest.raises(RuntimeError, match="timestamp fraction out of range"):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists()


def test_raw_cache_persists_oriented_basicflow_endpoints(tmp_path):
    _native_module()
    source = _pcap(tmp_path / "endpoints.pcap", [(0, _tcp(flags=2)), (1000, _tcp(flags=4))])
    options = pc.PcapOptions()
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, options, _identity(source, options))

    with pc._read_db(output) as db:
        columns = {
            row[1] for row in db.execute("PRAGMA table_info(native_flow_meta)")
        }
        assert {
            "source_ip", "source_port", "destination_ip", "destination_port"
        } <= columns
        row = db.execute(
            "SELECT source_ip,source_port,destination_ip,destination_port "
            "FROM native_flow_meta WHERE id=0"
        ).fetchone()
    assert row == ("10.0.0.1", 12345, "10.0.0.2", 443)


def test_pcapng_uses_the_same_rustiflow_link_decoder(tmp_path):
    module = _native_module()
    source = _pcapng(tmp_path / "mixed.pcapng")
    flows, stats = _collect(module.FlowReader(str(source), include_udp=True))
    # The raw-IP interface record is not accepted by RustiFlow's Ethernet/SLL
    # decoder. The remaining Ethernet records produce three TCP packets and
    # one UDP packet.
    assert stats[0] == 6
    assert stats[1] == 4
    assert sum(flow[3] for flow in flows) == 4
    tcp = next(flow for flow in flows if flow[1] == 6)
    assert tcp[3] == 3


def test_python_binding_has_no_cic_or_legacy_flow_mode():
    module = _native_module()
    assert not hasattr(module, "PcapReader")
    assert module.FLOW_API_VERSION = 6


def test_flowreader_defaults_match_rustiflow_protocol_policy(tmp_path, native):
    scapy = pytest.importorskip("scapy.all")
    path = tmp_path / "tcp-and-udp.pcap"
    tcp = (
        scapy.Ether()
        / scapy.IP(src="10.0.0.1", dst="10.0.0.2")
        / scapy.TCP(sport=12345, dport=443, flags="PA")
        / scapy.Raw(b"tcp")
    )
    udp = (
        scapy.Ether()
        / scapy.IP(src="10.0.0.3", dst="10.0.0.4")
        / scapy.UDP(sport=23456, dport=53)
        / scapy.Raw(b"udp")
    )
    scapy.wrpcap(str(path), [tcp, udp])

    reader = native.FlowReader(str(path))
    flows, _stats, done = reader.read_batch(32)
    assert done
    assert len(flows) == 2


def test_flowreader_sequence_feature_schema_and_packet_timing(tmp_path, native):
    import numpy as np
    from decimal import Decimal

    scapy = pytest.importorskip("scapy.all")
    path = tmp_path / "sequence-schema.pcap"
    forward = (
        scapy.Ether()
        / scapy.IP(src="10.0.0.1", dst="10.0.0.2", ttl=64, flags="DF")
        / scapy.TCP(sport=12345, dport=443, flags="PA", window=4096)
        / scapy.Raw(b"forward")
    )
    reverse = (
        scapy.Ether()
        / scapy.IP(src="10.0.0.2", dst="10.0.0.1", ttl=128, flags="MF")
        / scapy.TCP(sport=443, dport=12345, flags="S", window=2048)
        / scapy.Raw(b"reverse")
    )
    forward.time = Decimal("1700000000.000000")
    reverse.time = Decimal("1700000000.001000")
    scapy.wrpcap(str(path), [forward, reverse])

    reader = native.FlowReader(str(path), include_udp=False)
    flows, _stats, done = reader.read_batch(32)
    assert done and len(flows) == 1
    sequence = np.frombuffer(flows[0].sequence, dtype="<f8").reshape(15, -1)
    assert sequence.shape == (15, 2)
    assert sequence[0].tolist() == [1.0, -1.0]
    assert sequence[2].tolist() == [0.0, 1000.0]
    assert sequence[3].tolist() == [4096.0, 2048.0]
    assert sequence[4:12, 0].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert sequence[12].tolist() == [64.0, 128.0]
    assert sequence[13].tolist() == [1.0, 0.0]
    assert sequence[14].tolist() == [0.0, 1.0]


def test_pcap_cache_rejects_valid_prefix_when_final_record_is_truncated(tmp_path):
    import struct

    import pytest
    from hypertor.core import pcap_cache as pc

    pytest.importorskip("darkflow_native")
    frame = (
        b"\x00" * 12
        + b"\x08\x00"
        + b"\x45\x00\x00\x28\x00\x01\x00\x00\x40\x06\x00\x00"
        + b"\x0a\x00\x00\x01\x0a\x00\x00\x02"
        + b"\x30\x39\x01\xbb\x00\x00\x00\x01\x00\x00\x00\x00"
        + b"\x50\x10\x10\x00\x00\x00\x00\x00"
    )
    complete = struct.pack("<IIII", 1, 0, len(frame), len(frame)) + frame
    truncated = struct.pack("<IIII", 2, 0, 60, 60) + frame[:12]
    pcap = (
        b"\xd4\xc3\xb2\xa1"
        + struct.pack("<HHIIII", 2, 4, 0, 0, 65535, 1)
        + complete
        + truncated
    )
    path = tmp_path / "truncated.pcap"
    path.write_bytes(pcap)

    options = pc.PcapOptions()
    sources = pc._collect_raw_sources(tmp_path, options)
    with pytest.raises(pc.PcapReadError):
        pc._raw_cache(sources, options, tmp_path / "cache")
