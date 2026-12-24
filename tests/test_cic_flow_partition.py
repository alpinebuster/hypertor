"""Flow-boundary regression tests for the supplied Python CICFlowMeter rules."""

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
    fin_gc=False,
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
        cic_fin_trigger=fin_gc,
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
    # Exercise the production defaults, not test-only timeout/protocol overrides.
    options = pc.PcapOptions(**kwargs)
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


def test_default_timeout_and_udp_match_reference(tmp_path, monkeypatch):
    options = pc.PcapOptions()
    assert options.idle_timeout == 240.0
    assert options.include_udp is True
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [pkt(0), pkt(31, reverse=True), pkt(32, port=10001, protocol=17)],
    )
    assert rows == [(2, 31 * NS, 6, 2), (1, 0, 17, 1)]


def test_out_of_order_duration_uses_first_observed_timestamp(tmp_path, monkeypatch):
    packets = [pkt(100), pkt(70, reverse=True), pkt(110)]
    _, rows, _ = extract(tmp_path, monkeypatch, packets)
    assert rows == [(3, 10 * NS, 6, 3)]
    _, rows, _ = extract(tmp_path, monkeypatch, packets, flow_mode="legacy")
    assert rows == [(3, 40 * NS, 6, 3)]


def test_default_merges_syn_fin_rst_and_keeps_prefix_cap(tmp_path, monkeypatch):
    packets = [
        pkt(0, flags=2),
        pkt(1, reverse=True, flags=18),
        pkt(2, flags=1),
        pkt(3, reverse=True, flags=4),
        pkt(4, flags=2, seq=99),
        pkt(5, reverse=True),
        pkt(6, port=10001, protocol=17, flags=0),
        pkt(7, version=6),
    ]
    db, rows, capture = extract(tmp_path, monkeypatch, packets, packet_limit=2)
    assert rows == [(6, 5 * NS, 6, 2), (1, 0, 17, 1)]
    assert capture["packet_count"] == 8
    assert pc._load_sequence(db, 0)[0].tolist() == [1, -1]
    # The flow count is independent of the prefix cap.
    _, larger, _ = extract(tmp_path, monkeypatch, packets, packet_limit=256)
    assert [row[:3] for row in rows] == [row[:3] for row in larger]


def test_protocol_collision_and_tcp_only_option(tmp_path, monkeypatch):
    packets = [
        pkt(0),
        pkt(1, reverse=True, protocol=17, flags=0),
        pkt(2, port=10001, protocol=17, flags=0),
    ]
    _, rows, _ = extract(tmp_path, monkeypatch, packets)
    assert rows == [(2, NS, 0, 2), (1, 0, 17, 1)]
    _, rows, _ = extract(tmp_path, monkeypatch, packets, include_udp=False)
    assert rows == [(1, 0, 6, 1)]


def test_idle_buckets_reverse_direction_and_gc(tmp_path, monkeypatch):
    db, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(0),
            pkt(241, reverse=True),
            pkt(242),
            pkt(500),
            pkt(501),
        ],
    )
    assert rows == [(1, 0, 6, 1), (3, 259 * NS, 6, 3), (1, 0, 6, 1)]
    assert pc._load_sequence(db, 1)[0].tolist() == [-1, 1, 1]


def test_expiry_walks_numbered_buckets(tmp_path, monkeypatch):
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(0),
            pkt(241),
            pkt(722),
            pkt(723),
        ],
    )
    assert rows == [(1, 0, 6, 1), (1, 0, 6, 1), (2, NS, 6, 2)]


def test_exact_idle_and_duration_trigger_boundaries(tmp_path, monkeypatch):
    _, rows, _ = extract(tmp_path, monkeypatch, [pkt(0), pkt(240), pkt(241)])
    assert rows == [(2, 240 * NS, 6, 2), (1, 0, 6, 1)]
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(0),
            pkt(120),
            pkt(120.000000001),
            pkt(121),
        ],
    )
    assert rows == [(3, 120 * NS + 1, 6, 3), (1, 0, 6, 1)]


def test_gc_on_1000th_accepted_packet(tmp_path, monkeypatch):
    packets = [pkt(0, port=10002), pkt(0), pkt(90)]
    packets.extend(pkt(240, port=10001, protocol=17, flags=0) for _ in range(996))
    packets.extend(
        [
            pkt(240, version=6),
            pkt(240, port=10001, protocol=17, flags=0),
            pkt(241),
            pkt(241, port=10002),
        ]
    )
    _, rows, _ = extract(tmp_path, monkeypatch, packets, packet_limit=2)
    assert rows == [
        (1, 0, 6, 1),
        (2, 90 * NS, 6, 2),
        (997, 0, 17, 2),
        (1, 0, 6, 1),
        (1, 0, 6, 1),
    ]


def test_gc_packet_flags_branch_not_immediate_fin_close(tmp_path, monkeypatch):
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(0),
            pkt(90, flags=1),
            pkt(91, flags=1, fin_gc=True),
            pkt(92),
        ],
    )
    assert rows == [(3, 91 * NS, 6, 3), (1, 0, 6, 1)]
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(0),
            pkt(1, flags=1, fin_gc=True),
            pkt(2),
        ],
    )
    assert rows == [(3, 2 * NS, 6, 3)]


def test_out_of_order_capture_does_not_use_global_watermark(tmp_path, monkeypatch):
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(1000, port=10002),
            pkt(0),
            pkt(241),
            pkt(242),
            pkt(239),
        ],
    )
    # The last packet still joins bucket 0 because its gap is <= 240 s.
    assert rows == [(1, 0, 6, 1), (2, 239 * NS, 6, 2), (2, NS, 6, 2)]


def test_legacy_rules_remain_available(tmp_path, monkeypatch):
    _, rows, _ = extract(
        tmp_path,
        monkeypatch,
        [
            pkt(0, flags=2),
            pkt(1, flags=1),
            pkt(2),
            pkt(3, flags=4),
            pkt(4, flags=2, seq=5),
            pkt(5, flags=2, seq=6),
        ],
        flow_mode="legacy",
        include_udp=False,
        idle_timeout=30,
    )
    assert rows == [(2, NS, 6, 2), (2, NS, 6, 2), (1, 0, 6, 1), (1, 0, 6, 1)]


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
    pc._extract_to_sqlite(source, output, pc.PcapOptions(parser_backend="scapy"), {"stat": pc._stat(source)})
    with pc._read_db(output) as db:
        assert db.execute(
            "SELECT packet_count,protocol FROM flow_stats ORDER BY id"
        ).fetchall() == [(3, 6), (1, 17)]
        capture = json.loads(db.execute("SELECT json FROM capture_stats").fetchone()[0])
    assert capture["packet_count"] == 6
    assert capture["accepted_packet_count"] == 4
