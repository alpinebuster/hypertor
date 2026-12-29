from pathlib import Path


def test_all_active_pcap_and_byte_paths_are_darkflow_native():
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "hypertor/core/pcap_cache.py",
        root / "data/exps/NetMamba/netmamba_byte_tor.py",
        root / "data/exps/NetMambaPlus/prepare_netmambaplus_tor.py",
    ]
    for path in files:
        source = path.read_text(encoding="utf-8").lower()
        assert "scapy" not in source

    netmamba = files[1].read_text(encoding="utf-8")
    netmambaplus = files[2].read_text(encoding="utf-8")
    assert 'BYTE_BACKEND = "darkflow"' in netmamba
    assert 'BYTE_BACKEND = "darkflow"' in netmambaplus
    assert "decode_frame_byte_view" in (root / "hypertor/core/pcap_cache.py").read_text()
