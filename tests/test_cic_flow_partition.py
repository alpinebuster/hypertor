"""Flow-boundary regression tests for the shared PCAP flow contract."""

import dataclasses
import json
from decimal import Decimal

import pytest

from hypertor.core import pcap_cache as pc

NS = 1_000_000_000


def pkt(
    seconds,
    *,
    port=10000,
    reverse=False,
    protocol=6,
    flags=16,
    seq=0,
    version=4,
    ack=0,
    payload=0,
):
    src, dst = ("10.0.0.1", port), ("10.0.0.2", 443)
    if reverse:
        src, dst = dst, src
    return pc.PacketRecord(
        time_ns=int(Decimal(str(seconds)) * NS),
        version=version,
        protocol=protocol,
        src=src[0],
        dst=dst[0],
        sport=src[1],
        dport=dst[1],
        length=60,
        flags=flags,
        sequence=seq,
        window=1024 if protocol == 6 else 0,
        ttl=64,
        acknowledgment=ack,
        payload_length=payload,
    )


def extract(tmp_path, monkeypatch, packets, **kwargs):
    source = tmp_path / "tor-chat.pcap"
    source.write_bytes(b"synthetic")
    output = tmp_path / "raw.sqlite3"

    def decode(path, capture, **options):
        for packet in packets:
            capture["packet_count"] += 1
            t = packet.time_ns
            for key, choose in (("first_ns", min), ("last_ns", max)):
                old = capture[key]
                capture[key] = t if old is None else choose(old, t)
            yield packet

    monkeypatch.setattr(pc, "_iter_packet_records", decode)
    # Exercise production defaults unless a test explicitly overrides the policy.
    options = pc.PcapOptions(parser_backend="scapy", **kwargs)
    pc._extract_to_sqlite(source, output, options, {"stat": pc._stat(source)})
    with pc._read_db(output) as db:
        rows = db.execute(
            "SELECT s.packet_count,s.duration_ns,s.protocol,f.n "
            "FROM flow_stats s JOIN flows f ON f.id=s.id ORDER BY s.id"
        ).fetchall()
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
    assert len(rows) == capture["flow_count"]
    assert sum(row[0] for row in rows) == capture["accepted_packet_count"]
    return output, rows, capture


def test_generations_retransmit_and_protocol_isolation(tmp_path, monkeypatch):
    packets = [pkt(0, flags=2, seq=10), pkt(1, flags=2, seq=10),
               pkt(2, reverse=True, flags=18, ack=11),
               pkt(3, protocol=17), pkt(4, flags=2, seq=20),
               pkt(5, reverse=True, flags=4), pkt(6, flags=2, seq=20), pkt(7, flags=2, seq=30)]
    db, rows, _ = extract(tmp_path, monkeypatch, packets, packet_limit=2, include_udp=True)
    assert rows == [(5, 5*NS, 6, 2), (1, 0, 17, 1), (2, NS, 6, 2)]
    assert pc._load_sequence(db, 0)[0].tolist() == [1, 1]
    with pc._read_db(db) as conn:
        assert conn.execute("SELECT id FROM flows ORDER BY id").fetchall() == [(0,), (3,), (6,)]
    _, full, _ = extract(tmp_path, monkeypatch, packets, packet_limit=256, include_udp=True)
    assert [r[:3] for r in rows] == [r[:3] for r in full]


def test_fin_ack_and_syn_ack_first(tmp_path, monkeypatch):
    packets = [pkt(0, reverse=True, flags=18, ack=11), pkt(1, flags=2, seq=10),
               pkt(2, flags=17, seq=100), pkt(3, reverse=True, flags=17, seq=200, ack=101),
               pkt(4, flags=16, ack=201), pkt(5)]
    db, rows, _ = extract(tmp_path, monkeypatch, packets)
    assert rows == [(5, 4*NS, 6, 5), (1, 0, 6, 1)]
    assert pc._load_sequence(db, 0)[0].tolist() == [-1,1,1,-1,1]


def test_tcp_activity_gaps_and_signed_time(tmp_path, monkeypatch):
    db, rows, _ = extract(tmp_path, monkeypatch, [pkt(100), pkt(70, reverse=True), pkt(110),
                                                  pkt(350), pkt(591, reverse=True)], idle_timeout=240, active_timeout=3600)
    assert rows == [(4, 280*NS, 6, 4), (1, 0, 6, 1)]
    # PacketSequence uses saturating_sub against the first capture packet's
    # timestamp; an earlier timestamp regresses to elapsed=0, never negative.
    assert pc._load_sequence(db, 0)[2].tolist() == [0, 0, 10e6, 250e6]


def test_active_timeout_and_tcp_only(tmp_path, monkeypatch):
    packets = [pkt(t) for t in range(0, 3601, 200)] + [pkt(3601), pkt(3602, protocol=17)]
    _, rows, _ = extract(tmp_path, monkeypatch, packets, include_udp=False, idle_timeout=240, active_timeout=3600)
    assert rows == [(19, 3600*NS, 6, 19), (1, 0, 6, 1)]


def test_icmpv4_and_icmpv6_are_part_of_the_shared_flow_contract(tmp_path, monkeypatch):
    packets = [
        dataclasses.replace(pkt(0, protocol=1, flags=0), sport=0, dport=0),
        dataclasses.replace(pkt(1, protocol=1, flags=0, reverse=True), sport=0, dport=0),
        dataclasses.replace(pkt(2, protocol=58, version=6, flags=0), sport=0, dport=0),
        dataclasses.replace(pkt(3, protocol=58, version=6, flags=0, reverse=True), sport=0, dport=0),
    ]
    db, rows, capture = extract(tmp_path, monkeypatch, packets, include_udp=True)
    assert rows == [(2, NS, 1, 2), (2, NS, 58, 2)]
    assert capture["decoded_flow_packet_count"] == 4
    assert capture["accepted_flow_packet_count"] == 4
    assert capture["protocol_packet_counts"] == {"icmp": 2, "icmpv6": 2}
    assert capture["decoded_protocol_packet_counts"] == {"icmp": 2, "icmpv6": 2}


def test_scapy_decoder_extracts_icmpv4_and_icmpv6(tmp_path):
    pytest.importorskip("scapy.all")
    from scapy.all import Ether, IP, IPv6, ICMP, wrpcap
    from scapy.layers.inet6 import ICMPv6EchoRequest

    path = tmp_path / "icmp-scapy.pcap"
    wrpcap(
        str(path),
        [
            Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / ICMP(type=8),
            Ether() / IPv6(src="2001:db8::1", dst="2001:db8::2") / ICMPv6EchoRequest(),
        ],
    )
    records = list(pc._iter_scapy_packet_records(path, include_udp=True))
    assert [record.protocol for record in records] == [1, 58]
    assert all((record.sport, record.dport, record.flags, record.window) == (0, 0, 0, 0)
               for record in records)


def test_capture_scope_with_identical_bytes(tmp_path, monkeypatch):
    sources = []
    for name in ("a.pcap", "b.pcap"):
        source = tmp_path / name
        source.write_bytes(b"identical")
        sources.append({"path": name, "label": 1, **pc._stat(source)})
    def decode(path, capture, **kw):
        for record in (pkt(0), pkt(1)):
            pc._update_capture_stats(capture, record.time_ns)
            yield record
    monkeypatch.setattr(pc, "_iter_packet_records", decode)
    options = pc.PcapOptions(parser_backend="scapy")
    assert options.deduplicate and not options.include_udp
    ready, skipped = pc._collect_raw_sources(tmp_path, sources, tmp_path / "cache", options)
    selected, counts = pc._select_flows(ready, 0, 1, 2026)
    assert not skipped and counts == {1: 2}
    assert [fid for _, fid, _ in selected[1]] == [0, 0]
    assert len({db for db, _, _ in selected[1]}) == 2


def test_report_distinguishes_raw_eligible_retained(tmp_path, monkeypatch):
    db, _, _ = extract(tmp_path, monkeypatch, [pkt(0), pkt(1), pkt(2, port=10001)])
    record = {"path": "tor-chat.pcap", "label": 1, "size": 9}
    sources = [(record, db)]
    selected, eligible = pc._select_flows(sources, 1, 2, 0)
    stats = pc._dataset_statistics(
        "tcub", [record], sources, selected, eligible, [], "test"
    )
    assert stats["original_flows"] == 2
    assert stats["eligible_flows"] == stats["retained_flows"] == 1
    assert stats["per_pcap_flows"] == {"tor-chat.pcap": 2}


@pytest.mark.parametrize("extension", ["pcap", "pcapng"])
def test_real_capture_ipv4_tcp_udp_only(tmp_path, extension):
    scapy = pytest.importorskip("scapy.all")
    source = tmp_path / f"input.{extension}"
    packets = [
        scapy.Ether()
        / scapy.IP(src="10.0.0.1", dst="10.0.0.2")
        / scapy.TCP(sport=10000, dport=443, flags="S"),
        scapy.Ether()
        / scapy.IP(src="10.0.0.2", dst="10.0.0.1")
        / scapy.TCP(sport=443, dport=10000, flags="FA"),
        scapy.Ether()
        / scapy.IP(src="10.0.0.1", dst="10.0.0.2")
        / scapy.TCP(sport=10000, dport=443, flags="A"),
        scapy.Ether()
        / scapy.IP(src="10.0.0.1", dst="10.0.0.2")
        / scapy.UDP(sport=10001, dport=53),
        scapy.Ether() / scapy.IPv6(src="2001:db8::1", dst="2001:db8::2") / scapy.TCP(),
        scapy.Ether() / scapy.IP() / scapy.ICMP(),
    ]
    for index, packet in enumerate(packets):
        packet.time = Decimal("1700000000") + index
    if extension == "pcap":
        scapy.wrpcap(str(source), packets)
    else:
        with scapy.PcapNgWriter(str(source)) as writer:
            for packet in packets:
                writer.write(packet)
    output = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, output, pc.PcapOptions(parser_backend="scapy", include_udp=True), {"stat": pc._stat(source)})
    with pc._read_db(output) as db:
        assert db.execute(
            "SELECT packet_count,protocol FROM flow_stats ORDER BY id"
        ).fetchall() == [(3, 6), (1, 17), (1, 6)]
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
    assert capture["packet_count"] == 6
    assert capture["accepted_packet_count"] == 5


def test_syn_ack_does_not_split_and_whole_second_expiry(tmp_path, monkeypatch):
    packets = [pkt(0, flags=2, seq=10), pkt(1, reverse=True, flags=18, seq=100, ack=11),
               pkt(2, reverse=True, flags=18, seq=100, ack=11),
               pkt(3, reverse=True, flags=18, seq=200, ack=21),
               pkt(4, flags=2, seq=20), pkt(5, flags=16),
               pkt(6.000001, flags=16)]
    _, rows, _ = extract(tmp_path, monkeypatch, packets, idle_timeout=1, active_timeout=100)
    assert [row[0] for row in rows] == [7]
    _, rows, _ = extract(tmp_path, monkeypatch, [pkt(0), pkt(1), pkt(2), pkt(2.000001), pkt(2.999999), pkt(3)],
                         idle_timeout=100, active_timeout=2)
    assert [row[0] for row in rows] == [5, 1]


def test_default_bounded_lifetime_and_prefix_inventory(tmp_path, monkeypatch):
    # 301 continuously active packets, no SYN/FIN/RST. Native/Scapy default
    # active timeout is strict >120s, not packet_limit-based fragmentation.
    packets = [pkt(t) for t in range(301)]
    db, rows, capture = extract(tmp_path, monkeypatch, packets, packet_limit=5)
    assert rows == [(121, 120*NS, 6, 5), (121, 120*NS, 6, 5), (59, 58*NS, 6, 5)]
    assert capture["decoded_transport_packet_count"] == 301
    assert capture["discarded_continuation_packet_count"] == 0
    assert capture["stored_packet_count"] == 15
    assert capture["max_flow_packets"] == 121
    assert capture["prefix_capped_flows"] == 3
    with pc._read_db(db) as conn:
        assert conn.execute("SELECT id FROM flows ORDER BY id").fetchall() == [(0,), (121,), (242,)]
    _, rows_full, _ = extract(tmp_path, monkeypatch, packets, packet_limit=256)
    assert [r[:3] for r in rows_full] == [r[:3] for r in rows]


def test_tcp_idle_gap_starts_fresh_prefix(tmp_path, monkeypatch):
    packets = [pkt(0, flags=2, seq=100),
               pkt(1, reverse=True, flags=18, seq=500, ack=101),
               pkt(62), pkt(63), pkt(64), pkt(119), pkt(121), pkt(122)]
    db, rows, capture = extract(tmp_path, monkeypatch, packets)
    assert rows == [(2, NS, 6, 2), (3, 2*NS, 6, 3), (3, 3*NS, 6, 3)]
    assert capture["discarded_continuation_packet_count"] == 0
    assert capture["decoded_transport_packet_count"] == 8
    assert pc._load_sequence(db, 0)[2].tolist() == [0, 1e6]


def test_tcp_tail_reopens_after_active_timeout_and_reset(tmp_path, monkeypatch):
    # ACK-only continuations open a fresh flow after active expiry.
    packets = [pkt(0, flags=2, seq=100), pkt(1, reverse=True, flags=18, seq=500, ack=101)]
    packets += [pkt(i) for i in range(2, 125)]
    packets += [pkt(125, flags=2, seq=100),  # old SYN retransmission
                pkt(126, reverse=True, flags=18, seq=500, ack=101),
                pkt(127, flags=4), pkt(128, flags=2, seq=200),
                pkt(129, reverse=True, flags=18, seq=600, ack=201),
                pkt(130, flags=16), pkt(131, port=10001)]
    db, rows, capture = extract(tmp_path, monkeypatch, packets, packet_limit=3)
    assert rows == [(121, 120*NS, 6, 3), (7, 6*NS, 6, 3), (3, 2*NS, 6, 3), (1, 0, 6, 1)]
    assert capture["decoded_transport_packet_count"] == 132
    assert capture["discarded_continuation_packet_count"] == 0
    with pc._read_db(db) as conn:
        assert conn.execute("SELECT id FROM flows ORDER BY id").fetchall() == [(0,), (121,), (128,), (131,)]
    assert pc._load_sequence(db, 128)[pc.FEATURE_INDEX["syn_seq"]].tolist() == [1, 1, 0]


def test_same_tcp_tuple_idle_gap_not_new_handshake(tmp_path, monkeypatch):
    packets = [pkt(0, flags=2, seq=10), pkt(1, flags=16), pkt(7, flags=16),
               pkt(8, flags=2, seq=10), pkt(9, flags=2, seq=20),
               pkt(10, flags=16), pkt(11, port=10001)]
    _, rows, capture = extract(tmp_path, monkeypatch, packets, idle_timeout=5)
    assert rows == [(2, NS, 6, 2), (4, 3*NS, 6, 4), (1, 0, 6, 1)]
    assert capture.get("discarded_continuation_packet_count", 0) == 0


def test_udp_timeout_tail_reopens_immediately(tmp_path, monkeypatch):
    packets = [pkt(i, protocol=17) for i in range(126)]
    packets += [pkt(130, protocol=17), pkt(136, protocol=17), pkt(137, protocol=17)]
    _, rows, capture = extract(tmp_path, monkeypatch, packets, idle_timeout=5, include_udp=True)
    assert rows == [(121, 120*NS, 17, 121), (6, 9*NS, 17, 6), (2, NS, 17, 2)]
    assert capture["discarded_continuation_packet_count"] == 0


def test_syn_with_payload_and_delayed_syn_ack_not_new(tmp_path, monkeypatch):
    packets = [pkt(0, flags=2, seq=100, payload=8),
               pkt(1, reverse=True, flags=18, seq=500, ack=109),
               pkt(2, flags=16), pkt(8, flags=16),
               pkt(9, reverse=True, flags=18, seq=500, ack=109),
               pkt(10, flags=2, seq=100, payload=8),
               pkt(11, reverse=True, flags=18, seq=600, ack=201)]
    _, rows, capture = extract(tmp_path, monkeypatch, packets, idle_timeout=5)
    assert rows == [(3, 2*NS, 6, 3), (4, 3*NS, 6, 4)]
    assert capture.get("discarded_continuation_packet_count", 0) == 0


@pytest.mark.parametrize("protocol", [6, 17])
def test_default_idle_timeout_keeps_30_second_gap_and_expires_at_31(tmp_path, monkeypatch, protocol):
    options = pc.PcapOptions(include_udp=(protocol == 17))
    assert (options.idle_timeout, options.active_timeout) == (30.0, 120)
    assert options.include_udp is (protocol == 17) and options.deduplicate
    packets = [pkt(t, protocol=protocol) for t in (0, 30, 60.999999, 91.999999)]
    _, rows, capture = extract(tmp_path, monkeypatch, packets, include_udp=(protocol == 17))
    assert rows == [(3, 60_999_999_000, protocol, 3), (1, 0, protocol, 1)]
    assert capture["decoded_transport_packet_count"] == 4
