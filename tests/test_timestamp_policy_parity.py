"""Capture-clock and protocol-policy tests for the native DarkFlow path."""

from hypertor.core import pcap_cache as pc


def test_raw_parse_options_use_the_fixed_rustiflow_capture_contract():
    options = pc.PcapOptions()
    raw = pc._raw_parse_options(options)

    assert options.parser_backend == "darkflow"
    assert options.flow_mode == "darkflow"
    assert raw["parser_backend"] == "darkflow"
    assert raw["flow_mode"] == "darkflow"
    assert raw["timestamp_policy"] == "capture-clock-ns-record-us-flow-no-outlier-filter-v2"
    assert raw["timeout_policy"] == "darkflow-flowtable-strict-whole-seconds-v3"
    assert raw["idle_timeout"] == 30.0
    assert raw["active_timeout"] == 120


def test_tcp_only_is_the_default_and_non_tcp_requires_explicit_opt_in():
    default = pc.PcapOptions()
    with_udp = pc.PcapOptions(include_udp=True)

    assert default.include_udp is False
    assert with_udp.include_udp is True
    assert pc._raw_parse_options(default)["protocol_policy"] == "tcp-only-v1"
    assert pc._raw_parse_options(with_udp)["protocol_policy"] == "tcp-udp-icmp-v2"


def test_default_flow_timeouts_match_rustiflow_cli():
    from hypertor.core.pcap_cache import PcapOptions

    options = PcapOptions()
    assert options.idle_timeout == 120.0
    assert options.active_timeout == 3600
    assert options.expiration_check_interval == 60
