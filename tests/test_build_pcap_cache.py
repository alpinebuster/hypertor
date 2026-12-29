from hypertor.core import pcap_cache as pc


def test_pcap_cache_registry_covers_all_four_paper_datasets():
    supported = set(pc._DATASETS.values())
    assert {"cicdarknet", "tcub", "safesurf2025", "sc"}.issubset(supported)


def test_pcap_options_use_the_shared_darkflow_timeout_contract():
    options = pc.PcapOptions()
    assert options.flow_mode == "darkflow"
    assert options.idle_timeout == 30.0
    assert options.active_timeout == 120.0
