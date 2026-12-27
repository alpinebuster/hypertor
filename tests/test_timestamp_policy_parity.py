"""Capture-clock parity tests for DarkFlow and the Scapy fallback."""

from decimal import Decimal
from types import SimpleNamespace

from hypertor.core import pcap_cache as pc


def test_raw_parse_options_use_the_same_capture_clock_for_both_backends():
    darkflow = pc.PcapOptions(parser_backend="darkflow")
    scapy = pc.PcapOptions(parser_backend="scapy")
    darkflow_options = pc._raw_parse_options(darkflow)
    scapy_options = pc._raw_parse_options(scapy)
    assert darkflow_options["timestamp_policy"] == scapy_options["timestamp_policy"]
    assert darkflow_options["timeout_policy"] == scapy_options["timeout_policy"]
    assert darkflow_options["idle_timeout"] == scapy_options["idle_timeout"] == 30.0
    assert darkflow_options["active_timeout"] == scapy_options["active_timeout"] == 120
    assert darkflow_options["protocol_policy"] == scapy_options["protocol_policy"] == "tcp-only-v1"


def test_packet_timestamp_ns_preserves_decimal_capture_precision():
    packet = SimpleNamespace(time=Decimal("1700000000.123456789"))
    assert pc._packet_timestamp_ns(packet) == 1_700_000_000_123_456_789


def test_scapy_sequence_elapsed_time_matches_rust_saturating_sub():
    flow = pc._Flow(0, ("10.0.0.1", 10000), 100 * 1_000_000_000, 100 * 1_000_000_000, 6)
    first = pc.PacketRecord(
        time_ns=100 * 1_000_000_000, version=4, protocol=6,
        src="10.0.0.1", dst="10.0.0.2", sport=10000, dport=443,
        length=60, flags=0x10, sequence=1, window=1024, ttl=64,
    )
    earlier = pc.PacketRecord(
        time_ns=70 * 1_000_000_000, version=4, protocol=6,
        src="10.0.0.2", dst="10.0.0.1", sport=443, dport=10000,
        length=60, flags=0x10, sequence=2, window=1024, ttl=64,
    )
    assert pc._feature_row(flow, first)[2] == 0
    assert pc._feature_row(flow, earlier)[2] == 0


def test_tcp_only_is_the_default_and_non_tcp_requires_explicit_opt_in():
    default = pc.PcapOptions()
    legacy = pc.PcapOptions(include_udp=True)
    assert default.include_udp is False
    assert legacy.include_udp is True
    assert pc._raw_parse_options(default)["protocol_policy"] == "tcp-only-v1"
    assert pc._raw_parse_options(legacy)["protocol_policy"] == "tcp-udp-icmp-v2"
