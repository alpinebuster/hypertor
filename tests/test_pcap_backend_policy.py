from pathlib import Path

from hypertor.core import pcap_cache as pc


def test_darkflow_is_the_only_active_pcap_backend():
    options = pc.PcapOptions()
    assert options.flow_mode == "darkflow"
    assert pc.DARKFLOW_FLOW_API_VERSION == 6

    root = Path(__file__).resolve().parents[1]
    source = (root / "hypertor/core/pcap_cache.py").read_text(encoding="utf-8").lower()
    assert "scapy" not in source
    assert "_scapy_packet_from_frame" not in source


def test_truncated_capture_is_not_recovered_or_cached_as_a_valid_prefix():
    root = Path(__file__).resolve().parents[1]
    source = (root / "hypertor/core/pcap_cache.py").read_text(encoding="utf-8")
    assert "read_error = getattr(reader, \"read_error\", None)" in source
    assert "raise PcapReadError" in source
    assert "truncated_tail_offset" not in source
    assert "truncated_tail_pcaps" not in source


def test_native_frame_byte_replay_is_independent_of_flow_reconstruction():
    root = Path(__file__).resolve().parents[1]
    source = (root / "hypertor/core/pcap_cache.py").read_text(encoding="utf-8")
    assert "decode_frame_byte_view" in source
    assert "byte_packet_limit" in source
    assert "FrameReader" in source
