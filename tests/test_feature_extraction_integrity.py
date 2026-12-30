from pathlib import Path

from hypertor.core import pcap_cache as pc


def test_active_byte_adapters_do_not_import_scapy():
    assert pc.PcapOptions().flow_mode == "darkflow"
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "hypertor/core/pcap_cache.py",
        root / "hypertor/core/native_bytes.py",
        root / "data/exps/NetMamba/netmamba_byte_tor.py",
        root / "data/exps/NetMambaPlus/prepare_netmambaplus_tor.py",
        root / "data/exps/NetMambaPlus/netmambaplus_tor.py",
    ]
    for path in paths:
        source = path.read_text(encoding="utf-8").lower()
        assert "from scapy" not in source
        assert "import scapy" not in source


def test_native_byte_parser_is_part_of_cache_signature():
    root = Path(__file__).resolve().parents[1]
    netmamba = (root / "data/exps/NetMamba/netmamba_byte_tor.py").read_text()
    netmambaplus = (root / "data/exps/NetMambaPlus/prepare_netmambaplus_tor.py").read_text()
    assert "native_byte_parser_sha256" in netmamba
    assert "native_byte_parser_sha256" in netmambaplus
    assert 'BYTE_BACKEND = "darkflow"' in netmamba
    assert 'BYTE_BACKEND = "darkflow"' in netmambaplus
