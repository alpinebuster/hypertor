"""The former Python/Scapy flow partitioner is intentionally gone."""

import pytest

from hypertor.core import pcap_cache as pc


def test_flow_partition_is_fixed_to_darkflow():
    options = pc.PcapOptions()
    assert options.parser_backend == "darkflow"
    assert options.flow_mode == "darkflow"
    pc._validate_pcap_options(options)


def test_alternate_flow_and_parser_modes_are_rejected():
    options = pc.PcapOptions()
    with pytest.raises(ValueError, match="native DarkFlow"):
        pc._validate_pcap_options(
            pc.dataclasses.replace(options, parser_backend="scapy")
        )
    with pytest.raises(ValueError, match="Invalid DarkFlow-only"):
        pc.sequence_source_from_manifest(
            "darkflow",
            [{
                "flow_mode": "cicflowmeter",
                "parser_backend": "darkflow",
                "fallback_reason": None,
            }],
        )


def test_sequence_source_requires_every_capture_to_be_native_darkflow():
    manifest = [{
        "flow_mode": "darkflow",
        "parser_backend": "darkflow",
        "fallback_reason": None,
    }]
    assert pc.sequence_source_from_manifest("darkflow", manifest) == "darkflow_native_flow"
    with pytest.raises(ValueError, match="Only native DarkFlow"):
        pc.sequence_source_from_manifest("scapy", manifest)
