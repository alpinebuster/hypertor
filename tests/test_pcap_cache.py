"""Cache/view tests use injected native FlowReader ABI fixtures.

Real-PCAP integration cases require the compiled DarkFlow extension.
"""

from __future__ import annotations
import dataclasses
import importlib.util
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hypertor.aug.tcp.tor import TCPAugmentationConfig
from hypertor.core import pcap_cache as pc
from darkflow_fakes import FakeFlowReader, PacketRecord, feature_row


@pytest.mark.parametrize(
    "filename,label",
    [
        ("BROWSING_gate_SSL_Browsing.pcap", 0),
        ("CHAT_gate_facebook_chat.pcap", 1),
        ("MAIL_gate_Email_IMAP_filetransfer.pcap", 2),
        ("MAIL_Gateway_Thunderbird_POP.pcap", 2),
        ("FILE-TRANSFER_gate_SFTP_filetransfer.pcap", 3),
        ("P2P_tor_p2p_multipleSpeed.pcap", 4),
        ("Torrent01.pcapng", 4),
        ("AUDIO_tor_spotify2.pcap", 5),
        ("tor_spotify2-1.pcap", 5),
        ("torVimeo1.pcap", 6),
        ("torYoutube2.pcap", 6),
        ("VIDEO_Youtube_HTML5_Gateway.pcap", 6),
        ("VOIP_gate_facebook_Audio.pcap", 7),
        ("tor - Audio 1_21598_20250219000000.pcap", 5),
        ("tor - browsing 2.pcap", 0),
        ("tor - email2 .pcap", 2),
        ("tor-ftp3_00001_20200427144351.pcap", 3),
        ("tor-browsing2_10504_20250310000000.pcap", 0),
        ("tor - VOIP 1.pcap", 7),
        ("streaming/anything.pcap", 6),
    ],
)
def test_labels(filename, label):
    assert pc.infer_label(filename) == label


@pytest.mark.parametrize(
    "filename", ["torFacebook.pcap", "torGoogle.pcap", "torTwitter.pcap"]
)
def test_ambiguous_labels_require_override(filename):
    with pytest.raises(ValueError, match="label"):
        pc.infer_label(filename)
    assert pc.infer_label(filename, {filename: "Browsing"}) == 0
    assert pc.infer_label(filename, {filename: None}) is None


def test_hypertor_feature_view_is_named_and_keeps_raw_schema():
    assert len(pc.FEATURE_NAMES) == 15
    assert pc.HYPERTOR_FEATURE_NAMES == (
        "signed_log_packet_length",
        "signed_log_relative_time",
        "signed_log_iat",
    )
    source = np.arange(pc.LEN_FEATURES * 4, dtype=np.float32).reshape(
        pc.LEN_FEATURES, 4
    )
    selected = pc.select_hypertor_feature_axis(source, axis=0)
    assert selected.shape == (3, 4)
    np.testing.assert_array_equal(selected, source[:3])
    batched = source[None, None]
    selected_batched = pc.select_hypertor_feature_axis(batched, axis=2)
    assert selected_batched.shape == (1, 1, 3, 4)
    np.testing.assert_array_equal(selected_batched, batched[:, :, :3])


def test_pkt_usec_seq_is_signed_relative_microseconds():
    from types import SimpleNamespace
    flow = SimpleNamespace(origin=("10.0.0.1", 1234), sequence_first_us=None)

    def packet(timestamp_ns):
        return PacketRecord(
            time_ns=timestamp_ns,
            version=4,
            protocol=6,
            src="10.0.0.1",
            dst="10.0.0.2",
            sport=1234,
            dport=443,
            length=100,
            flags=0,
            sequence=0,
            window=4096,
            ttl=64,
        )

    # Raw timestamps remain in capture order, including the -20 us regression.
    # Chronological IAT is derived separately and never rewrites this row.
    timestamps = [
        1_000_000_000,
        1_000_100_000,
        1_000_080_000,
        1_000_130_000,
    ]
    elapsed = [feature_row(flow, packet(t))[2] for t in timestamps]
    assert elapsed == [0.0, 100.0, 80.0, 130.0]



def test_raw_timestamps_match_native_integer_microseconds():
    from types import SimpleNamespace
    flow = SimpleNamespace(origin=("10.0.0.1", 1234), sequence_first_us=None)
    packet = PacketRecord(0, 4, 6, "10.0.0.1", "10.0.0.2", 1234, 443,
                          40, 16, 0, 4096, 64)
    elapsed = [feature_row(flow, dataclasses.replace(packet, time_ns=t))[2]
               for t in (0, 400, 800, 1200)]
    np.testing.assert_allclose(elapsed, [0.0, 0.0, 0.0, 1.0])


def test_real_native_decoder_tcp_header_sizes(tmp_path):
    extension = pytest.importorskip("darkflow_native")
    assert extension.FLOW_API_VERSION == pc.DARKFLOW_FLOW_API_VERSION
    scapy = pytest.importorskip("scapy.all")
    path = tmp_path / "headers.pcap"
    packets = [
        scapy.Ether()/scapy.IP()/scapy.TCP(flags="A"),
        scapy.Ether()/scapy.IP()/scapy.TCP(flags="A", options=[("Timestamp", (1, 2))])/b"hello",
        scapy.Ether()/scapy.IP(flags="MF")/scapy.TCP(flags="A")/b"fragment",
    ]
    scapy.wrpcap(str(path), packets)
    reader = extension.FlowReader(str(path), include_udp=False, packet_limit=8)
    flows, _stats, done = reader.read_batch(1024)
    assert done and len(flows) == 1
    assert list(flows[0][8]) == [40, 52, 0]


def test_signed_log_normalization_uses_length_elapsed_and_iat_without_clipping():
    x = np.zeros((pc.LEN_FEATURES, 4), dtype=np.float32)
    x[0] = [1.0, -1.0, 1.0, 0.0]
    x[1] = [1500.0, 750.0, 8080.0, 0.0]
    # Raw cache stores cumulative relative time, not per-packet IAT.
    x[2] = [0.0, 1_000_000.0, 1_500_000.0, 0.0]

    normalized = pc._normalize_features(x)
    length_denominator = np.log1p(1500.0)
    elapsed_denominator = np.log1p(120_000_000.0)
    iat_denominator = np.log1p(1_000_000.0)
    np.testing.assert_allclose(
        normalized[0],
        [
            np.log1p(1500.0) / length_denominator,
            -np.log1p(750.0) / length_denominator,
            np.log1p(8080.0) / length_denominator,
            0.0,
        ],
    )
    np.testing.assert_allclose(
        normalized[1],
        [
            0.0,
            -np.log1p(1_000_000.0) / elapsed_denominator,
            np.log1p(1_500_000.0) / elapsed_denominator,
            0.0,
        ],
    )
    np.testing.assert_allclose(
        normalized[2],
        [
            0.0,
            -np.log1p(1_000_000.0) / iat_denominator,
            np.log1p(500_000.0) / iat_denominator,
            0.0,
        ],
    )
    assert normalized[0, 2] > 1.0  # 8080-byte packets are compressed, not clipped.
    assert np.isfinite(normalized[:3]).all()


def test_iat_is_differenced_in_float64_before_model_cast():
    x = np.zeros((pc.LEN_FEATURES, 3), dtype=np.float64)
    x[0] = [1.0, -1.0, 1.0]
    x[2] = [0.0, 100_000_000.0, 100_000_001.0]

    normalized = pc._normalize_features(x)
    np.testing.assert_allclose(
        normalized[2],
        [
            0.0,
            -np.log1p(100_000_000.0) / np.log1p(1_000_000.0),
            np.log1p(1.0) / np.log1p(1_000_000.0),
        ],
    )
    np.testing.assert_allclose(
        normalized[1],
        [
            0.0,
            -np.log1p(100_000_000.0) / np.log1p(120_000_000.0),
            np.log1p(100_000_001.0) / np.log1p(120_000_000.0),
        ],
    )



def test_iat_precision_through_clean_and_augmented_fit():
    from hypertor.aug.tcp.tor import TCPSequenceSimulator
    raw = np.zeros((pc.LEN_FEATURES, 3), dtype=np.float64)
    raw[0] = 1
    raw[1] = 40
    raw[2] = [0, 100_000_000, 100_000_001]
    sim = TCPSequenceSimulator(TCPAugmentationConfig(target_seq_len=5))
    for fitted in (pc._fit(raw, 5), sim.augment_tcp_sequence(raw)):
        assert fitted.dtype == np.float64
        normalized = pc._normalize_features(fitted)
        assert normalized.dtype == np.float32
        assert normalized[2, 2] == pytest.approx(np.log1p(1) / np.log1p(1e6))
        assert not np.any(normalized[:, 3:])


def test_tcp_header_metadata_round_trip(tmp_path, monkeypatch):
    import dataclasses
    source = tmp_path / "fixture.pcap"
    source.write_bytes(b"fixture")
    database = tmp_path / "fixture.sqlite"
    packets = [dataclasses.replace(p, tcp_header_bytes=52) for p in records(1, 8)]
    monkeypatch.setattr(
        pc, "_native_flow_reader",
        lambda path, options: FakeFlowReader(packets, options),
    )
    pc._extract_to_sqlite(source, database, pc.PcapOptions(packet_limit=4, parser_backend="darkflow"),
                          {"stat": pc._stat(source)})
    raw, protocol = pc._load_sequence_and_protocol(database, 0)
    assert raw.shape == (15, 4) and protocol == 6
    np.testing.assert_array_equal(pc._load_tcp_headers(database, 0), [52]*4)


def records(nflows=5, npackets=8):
    for flow in range(nflows):
        for index in range(npackets):
            upstream = index % 2 == 0
            yield PacketRecord(
                time_ns=1_700_000_000_000_000_000 + flow * 1_000_000 + index * 10_000,
                version=4,
                protocol=6,
                src="10.0.0.1" if upstream else "10.0.0.2",
                dst="10.0.0.2" if upstream else "10.0.0.1",
                sport=10000 + flow if upstream else 443,
                dport=443 if upstream else 10000 + flow,
                length=80 + index,
                flags=2 if index == 0 else 24,
                sequence=100 + index,
                window=4096,
                ttl=64,
                df=1,
            )


@pytest.fixture
def setup_data(tmp_path, monkeypatch):
    root = tmp_path / "pcaps"
    root.mkdir()
    (root / "tor-chat.pcap").write_bytes(b"chat-input")
    (root / "tor-video.pcap").write_bytes(b"video-input-longer")
    calls = []

    def native_reader(path, options):
        calls.append(path.name)
        return FakeFlowReader(records(), options)

    monkeypatch.setattr(pc, "_native_flow_reader", native_reader)
    config = SimpleNamespace(
        dataset_name="tcub",
        pcap_path=str(root),
        cache_path=str(tmp_path / "cache"),
        tcp_aug_config=TCPAugmentationConfig(
            target_seq_len=30,
            drop_seq_len=3,
            simulation_seeds=(2000, 2001),
            simulation_samples_perclass=2,
        ),
        pcap_options={
            "packet_limit": 64,
            "parser_backend": "darkflow",
            "idle_timeout": 120.0,
            "include_udp": False,
            "deduplicate": True,
        },
        num_samples_per_label=4,
        shuffle_labels_seed=0,
        pcap_train_fraction=0.0,
        use_label_subset=[1, 6],
        balanced_batches=True,
    )
    return config, calls


def load(config):
    return pc.load_pcap_dataset(config, (3, config.tcp_aug_config.target_seq_len))


def test_hypertor_view_cache_stores_only_three_feature_planes(setup_data):
    config, _ = setup_data
    loaded = load(config)
    assert all(array.shape[2] == 3 for array in loaded.values())
    view_files = list(
        (Path(config.cache_path) / "pcap" / config.dataset_name / "views").glob("*.npz")
    )
    assert len(view_files) == 1
    with np.load(view_files[0], allow_pickle=False) as stored:
        class_arrays = [stored[key] for key in stored.files if key.startswith("class_")]
    assert class_arrays
    assert all(array.shape[2] == 3 for array in class_arrays)


def test_first_parse_second_cache_hit(setup_data, monkeypatch):
    config, calls = setup_data
    first = load(config)
    assert len(calls) == 2
    assert set(first) == {1, 6}  # Missing classes do not renumber other labels.
    assert first[1].shape == (4, 1, 3, 30)
    directions = np.asarray([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64)
    lengths = np.arange(80.0, 88.0)
    np.testing.assert_allclose(
        first[1][0, 0, 0, :8],
        directions * (np.log1p(lengths) / np.log1p(1500.0)),
    )
    elapsed = np.arange(8.0) * 10.0
    np.testing.assert_allclose(
        first[1][0, 0, 1, :8],
        directions * (np.log1p(elapsed) / np.log1p(120_000_000.0)),
    )
    expected_iat = np.log1p(10.0) / np.log1p(1e6)
    np.testing.assert_allclose(
        first[1][0, 0, 2, :8],
        directions * np.asarray([0.0] + [expected_iat] * 7),
    )
    assert (first[1][..., 8:] == 0).all()

    def forbidden(*args, **kwargs):
        raise AssertionError("Cache hit must not decode PCAP or run simulator")

    monkeypatch.setattr(pc, "_native_flow_reader", forbidden)
    monkeypatch.setattr(
        "hypertor.aug.tcp.tor.TCPSequenceSimulator.augment_tcp_sequence", forbidden
    )
    second = load(config)
    for label in first:
        np.testing.assert_array_equal(first[label], second[label])


def test_aug_change_reuses_raw_and_preserves_source_flow_count(setup_data):
    config, calls = setup_data
    load(config)
    config.tcp_aug_config.simulate_packet_loss = True
    output = load(config)
    assert len(calls) == 2
    assert output[1].shape == (4, 1, 3, 30)
    assert len(list(Path(config.cache_path).rglob("*.npz"))) == 2


@pytest.mark.parametrize(
    "flag",
    [
        "simulate_nagle",
        "simulate_packet_shift",
        "simulate_packet_loss",
        "simulate_packet_duplication",
    ],
)
def test_all_aug_flags_are_connected(setup_data, flag):
    config, calls = setup_data
    setattr(config.tcp_aug_config, flag, True)
    output = load(config)
    assert len(calls) == 2
    assert output[6].shape[0] == 4
    assert np.isfinite(output[6]).all()


def test_disabled_aug_preserves_original_flow_count(setup_data):
    config, _ = setup_data
    config.tcp_aug_config.simulation_seeds = (2000, 2026)
    config.tcp_aug_config.simulation_samples_perclass = 6
    assert load(config)[1].shape[0] == 4


def test_seed_range_is_seed_pool_not_sample_multiplier(setup_data):
    config, _ = setup_data
    config.tcp_aug_config.simulate_packet_shift = True
    config.tcp_aug_config.simulation_seeds = (2000, 2026)
    config.tcp_aug_config.simulation_samples_perclass = 6
    # The seed range supplies deterministic choices; the class-level budget
    # caps distinct augmented source Flows and never multiplies rows by 27.
    output = load(config)
    assert output[1].shape[0] == 4
    view = next(Path(config.cache_path).rglob("*.npz"))
    with np.load(view, allow_pickle=False) as stored:
        assert len(np.unique(stored["base_id_1"])) == 4
        assert np.sum(stored["seed_1"] >= 0) == 4


def test_rngs_unchanged_and_rebuild_deterministic(setup_data):
    config, _ = setup_data
    config.tcp_aug_config.simulate_packet_shift = True
    config.tcp_aug_config.simulate_packet_duplication = True
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    cudnn_before = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    first = load(config)
    assert py_before == random.getstate()
    after = np.random.get_state()
    assert np_before[0] == after[0] and np_before[2:] == after[2:]
    np.testing.assert_array_equal(np_before[1], after[1])
    assert torch.equal(torch_before, torch.get_rng_state())
    assert cudnn_before == (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    for path in Path(config.cache_path).rglob("*.npz"):
        path.unlink()
    second = load(config)
    for label in first:
        np.testing.assert_array_equal(first[label], second[label])


def test_target_length_change_reuses_raw(setup_data):
    config, calls = setup_data
    load(config)
    config.tcp_aug_config.target_seq_len = 20
    assert load(config)[1].shape[-1] == 20
    assert len(calls) == 2


def test_parser_parameter_change_rebuilds_raw(setup_data):
    config, calls = setup_data
    load(config)
    config.pcap_options["idle_timeout"] = 60.0
    load(config)
    assert len(calls) == 4


def test_changed_file_only_reparses_that_file(setup_data):
    config, calls = setup_data
    load(config)
    source = Path(config.pcap_path) / "tor-chat.pcap"
    source.write_bytes(b"new-content-of-different-size")
    load(config)
    assert calls.count("tor-chat.pcap") == 2
    assert calls.count("tor-video.pcap") == 1


def test_added_file_only_parses_new_file(setup_data):
    config, calls = setup_data
    load(config)
    (Path(config.pcap_path) / "tor-email.pcap").write_bytes(b"email-data")
    assert set(load(config)) == {1, 2, 6}
    assert len(calls) == 3


def test_deleted_file_does_not_reuse_stale_view(setup_data):
    config, calls = setup_data
    load(config)
    (Path(config.pcap_path) / "tor-video.pcap").unlink()
    assert set(load(config)) == {1}
    assert len(calls) == 2


def test_corrupt_view_rebuilt_from_raw(setup_data):
    config, calls = setup_data
    before = load(config)
    for path in Path(config.cache_path).rglob("*.npz"):
        path.write_bytes(b"broken")
    after = load(config)
    assert len(calls) == 2
    np.testing.assert_array_equal(before[1], after[1])


def test_duplicate_content_not_just_size(setup_data):
    config, calls = setup_data
    root = Path(config.pcap_path)
    (root / "tor-chat2.pcap").write_bytes((root / "tor-chat.pcap").read_bytes())
    load(config)
    assert len(calls) == 2
    # Same size but different bytes must NOT be skipped.
    (root / "tor-chat3.pcap").write_bytes(
        b"X" * len((root / "tor-chat.pcap").read_bytes())
    )
    load(config)
    assert len(calls) == 3


def test_identical_content_conflicting_labels_fails(setup_data):
    config, _ = setup_data
    root = Path(config.pcap_path)
    (root / "tor-video.pcap").write_bytes((root / "tor-chat.pcap").read_bytes())
    with pytest.raises(ValueError, match="conflicting labels"):
        load(config)


def test_label_manifest_and_flat_default(setup_data):
    config, calls = setup_data
    root = Path(config.pcap_path)
    child = root / "slices"
    child.mkdir()
    (child / "tor-email.pcap").write_bytes(b"should-not-be-read")
    ambiguous = root / "torFacebook.pcap"
    ambiguous.write_bytes(b"different-facebook-content")
    with pytest.raises(ValueError, match="label"):
        load(config)
    manifest = root / "labels.json"
    manifest.write_text(json.dumps({"torFacebook.pcap": "Browsing"}))
    config.pcap_options["label_map"] = str(manifest)
    assert set(load(config)) == {0, 1, 6}
    assert len(calls) == 3


def test_sample_limit_and_provenance(setup_data):
    config, _ = setup_data
    config.num_samples_per_label = 0
    config.tcp_aug_config.simulate_packet_loss = True
    config.tcp_aug_config.simulation_samples_perclass = 0
    assert load(config)[1].shape[0] == 5
    file = next(Path(config.cache_path).rglob("*.npz"))
    stats = json.loads(file.with_suffix(".stats.json").read_text())
    assert all(
        int(item["eligible"]) == int(item["retained"])
        for item in stats["class_statistics"].values()
    )
    with np.load(file, allow_pickle=False) as stored:
        assert len(set(stored["base_id_1"])) == 5
        assert len(stored["source_1"]) == 5
        assert set(stored["seed_1"]) <= {-1, 2000, 2001}
        assert np.sum(stored["seed_1"] >= 0) == 5


def test_shape_and_num_flows_fail_fast(setup_data):
    config, _ = setup_data
    with pytest.raises(ValueError, match="flows_shape"):
        pc.load_pcap_dataset(config, (3, 31))
    with pytest.raises(ValueError, match="exactly 3 input features"):
        pc.load_pcap_dataset(config, (15, 30))
    with pytest.raises(ValueError, match="exactly 3 input features"):
        pc.load_pcap_dataset(config, (2, 30))
    config.tcp_aug_config.num_newold_flows = 2
    with pytest.raises(ValueError, match="newold_flows=1"):
        load(config)


def test_empty_or_short_flows_fail(setup_data, monkeypatch):
    config, _ = setup_data
    monkeypatch.setattr(
        pc, "_native_flow_reader",
        lambda path, options: FakeFlowReader(records(npackets=2), options),
    )
    with pytest.raises(ValueError, match="No transport flow"):
        load(config)


def test_parse_failure_no_published_partial_cache(setup_data, monkeypatch):
    config, _ = setup_data

    def broken(path, options):
        raise RuntimeError("bad capture")

    monkeypatch.setattr(pc, "_native_flow_reader", broken)
    with pytest.raises(RuntimeError, match="bad capture"):
        load(config)
    assert not list(Path(config.cache_path).rglob("*.sqlite3"))
    assert not list(Path(config.cache_path).rglob("*.npz"))


def test_same_syn_retransmission_and_new_isn_stay_in_live_flow(setup_data, monkeypatch):
    config, _ = setup_data
    source = list(records(nflows=1, npackets=4))
    sequence = [source[0], source[0], *source[1:]]
    next_connection = [
        dataclasses.replace(
            item, sequence=item.sequence + 999, time_ns=item.time_ns + 1_000_000
        )
        for item in source
    ]
    monkeypatch.setattr(
        pc, "_native_flow_reader",
        lambda path, options: FakeFlowReader(sequence + next_connection, options),
    )
    assert load(config)[1].shape[0] == 1


def test_prefix_cap_does_not_create_extra_flow(setup_data, monkeypatch):
    config, _ = setup_data
    config.pcap_options["packet_limit"] = 30
    monkeypatch.setattr(
        pc, "_native_flow_reader",
        lambda path, options: FakeFlowReader(records(nflows=1, npackets=100), options),
    )
    assert load(config)[1].shape == (1, 1, 3, 30)


def test_episode_missing_class_and_insufficient_samples(setup_data):
    config, _ = setup_data
    output = load(config)
    model = SimpleNamespace(num_labels=2, num_transformer_samples=4, num_cnn_samples=4)
    pc.validate_episode(config, model, output)
    config.use_label_subset = [1, 4]
    with pytest.raises(ValueError, match="absent"):
        pc.validate_episode(config, model, output)
    config.use_label_subset = [1, 6]
    model.num_cnn_samples = 20
    with pytest.raises(ValueError, match="insufficient"):
        pc.validate_episode(config, model, output)


@pytest.mark.parametrize("extension", ["pcap", "pcapng"])
def test_real_native_pcap_ipv4_ipv6_udp_filter(tmp_path, extension):
    scapy = pytest.importorskip(
        "scapy.all", reason="Real PCAP integration requires Scapy"
    )
    pytest.importorskip(
        "darkflow_native", reason="Real PCAP integration requires the DarkFlow Python extension"
    )
    from decimal import Decimal

    root = tmp_path / "real"
    root.mkdir()
    path = root / f"tor-chat.{extension}"
    packets = []
    for version in (4, 6):
        src, dst = (
            ("10.0.0.1", "10.0.0.2") if version == 4 else ("2001:db8::1", "2001:db8::2")
        )
        for index in range(4):
            a, b = (src, dst) if index % 2 == 0 else (dst, src)
            network = (
                scapy.IP(src=a, dst=b) if version == 4 else scapy.IPv6(src=a, dst=b)
            )
            sport, dport = (12345, 443) if index % 2 == 0 else (443, 12345)
            packet = (
                scapy.Ether()
                / network
                / scapy.TCP(sport=sport, dport=dport, flags="PA")
                / scapy.Raw(b"hello")
            )
            packet.time = Decimal("1700000000") + Decimal(index) / 1000
            packets.append(packet)
    packets.append(scapy.Ether() / scapy.IP() / scapy.UDP())
    if extension == "pcap":
        scapy.wrpcap(str(path), packets)
    else:
        with scapy.PcapNgWriter(str(path)) as writer:
            for packet in packets:
                writer.write(packet)
    config = SimpleNamespace(
        dataset_name="tcub",
        pcap_path=str(root),
        cache_path=str(tmp_path / "cache"),
        tcp_aug_config=TCPAugmentationConfig(target_seq_len=30, drop_seq_len=4),
        pcap_options={
            "parser_backend": "darkflow",
            "include_udp": False,
        },
        num_samples_per_label=0,
        shuffle_labels_seed=0,
    )
    result = load(config)[1]
    assert result.shape == (2, 1, 3, 30)
    signs = np.asarray([1.0, -1.0, 1.0, -1.0])
    expected_length = np.log1p(45.0) / np.log1p(1500.0)
    np.testing.assert_allclose(result[0, 0, 0, :4], signs * expected_length)
    # Both signed elapsed time and signed per-packet IAT are model channels.
    expected_elapsed = signs * np.log1p([0, 1000, 2000, 3000]) / np.log1p(120e6)
    np.testing.assert_allclose(result[0, 0, 1, :4], expected_elapsed)
    expected_iat = signs * np.log1p([0, 1000, 1000, 1000]) / np.log1p(1e6)
    for flow in result:
        np.testing.assert_allclose(flow[0, 2, :4], expected_iat)


def test_two_processes_share_one_build(setup_data, monkeypatch, tmp_path):
    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("Linux/macOS fork required")
    config, _ = setup_data
    parsed = tmp_path / "parse_calls.txt"

    def native_reader(path, options):
        with parsed.open("a") as stream:
            stream.write(path.name + "\n")
        return FakeFlowReader(records(), options)

    monkeypatch.setattr(pc, "_native_flow_reader", native_reader)
    context = multiprocessing.get_context("fork")
    start = context.Event()
    queue = context.Queue()

    def worker():
        start.wait()
        try:
            output = load(config)
            queue.put((True, output[1].shape))
        except Exception as exc:
            queue.put((False, repr(exc)))

    jobs = [context.Process(target=worker) for _ in range(2)]
    for job in jobs:
        job.start()
    start.set()
    results = [queue.get(timeout=30) for _ in jobs]
    for job in jobs:
        job.join(timeout=30)
        assert job.exitcode == 0
    assert all(result == (True, (4, 1, 3, 30)) for result in results)
    assert len(parsed.read_text().splitlines()) == 2


@pytest.mark.parametrize("augment_individually", [False, True])
@pytest.mark.parametrize("random_config_enabled", [False, True])
def test_disabled_image_augmentation_does_not_need_torchvision(
    monkeypatch, augment_individually, random_config_enabled
):
    import builtins

    real_import = builtins.__import__

    def without_torchvision(name, *args, **kwargs):
        if name == "torchvision" or name.startswith("torchvision."):
            raise AssertionError("Disabled image augmentation imported torchvision")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_torchvision)
    from hypertor.core import datasets

    random_config = (
        datasets.RandomizedAugmentationConfig(
            smooth_probability=0.0, negate_probability=0.0
        )
        if random_config_enabled
        else None
    )
    augmentation = datasets.AugmentationConfig(random_config=random_config)
    samples = torch.arange(24, dtype=torch.float32).reshape(2, 1, 3, 4)
    result = augmentation.process(
        samples, augment_individually=augment_individually
    )
    torch.testing.assert_close(result, samples, rtol=0, atol=0)


def test_existing_task_generator_consumes_new_shape(setup_data):
    from hypertor.core import datasets

    config, _ = setup_data
    config.augment_individually = False
    output = load(config)
    generator = datasets.TaskGenerator(
        config, output, num_labels=2, use_label_subset=[1, 6]
    )
    augmentation = datasets.AugmentationConfig(random_config=None)
    batches = generator.get_batches([4, 4], augmentation, [0, 0])
    assert len(batches) == 2
    for samples, labels, classes in batches:
        assert samples.shape == (4, 1, 3, 30)
        assert samples.dtype == torch.float32
        assert sorted(labels.tolist()) == [0, 0, 1, 1]
        assert set(classes.tolist()) == {1, 6}


def test_different_aug_combinations_do_not_collide(setup_data):
    config, calls = setup_data
    config.tcp_aug_config.simulate_packet_loss = True
    config.tcp_aug_config.simulate_packet_shift = True
    load(config)
    config.tcp_aug_config.simulate_packet_shift = False
    config.tcp_aug_config.simulate_nagle = True
    load(config)
    assert len(calls) == 2
    assert len(list(Path(config.cache_path).rglob("*.npz"))) == 2


def test_default_cache_identity_does_not_hash_code_or_cache_files(
    setup_data, monkeypatch
):
    config, calls = setup_data

    def forbidden_hash(path):
        raise AssertionError(f"Unexpected file-content hashing: {path}")

    monkeypatch.setattr(pc, "_file_sha256", forbidden_hash)
    first = load(config)
    second = load(config)
    np.testing.assert_array_equal(first[1], second[1])
    assert len(calls) == 2


def test_disabled_augmentation_parameters_do_not_invalidate_view(setup_data):
    config, calls = setup_data
    first = load(config)
    config.tcp_aug_config.max_rate = 0.12
    config.tcp_aug_config.max_rtt = 0.25
    config.tcp_aug_config.mss = 900
    config.tcp_aug_config.anomaly_delay = 0.8
    config.tcp_aug_config.loc = 0.02
    config.tcp_aug_config.scale = 0.04
    config.tcp_aug_config.seed = 1234
    config.tcp_aug_config.simulation_seeds = (10, 20)
    config.tcp_aug_config.simulation_samples_perclass = 1
    second = load(config)
    np.testing.assert_array_equal(first[1], second[1])
    assert len(calls) == 2
    assert len(list(Path(config.cache_path).rglob("*.npz"))) == 1


def test_only_active_augmentation_parameters_invalidate_view(setup_data):
    config, calls = setup_data
    config.tcp_aug_config.simulate_packet_loss = True
    load(config)

    # Nagle and delay-distribution parameters do not affect packet-loss-only runs.
    config.tcp_aug_config.max_rtt = 0.25
    config.tcp_aug_config.mss = 900
    config.tcp_aug_config.anomaly_delay = 0.8
    config.tcp_aug_config.loc = 0.02
    config.tcp_aug_config.scale = 0.04
    load(config)
    assert len(list(Path(config.cache_path).rglob("*.npz"))) == 1

    # max_rate is used by packet loss, so this change must create a new view.
    config.tcp_aug_config.max_rate = 0.12
    load(config)
    assert len(list(Path(config.cache_path).rglob("*.npz"))) == 2
    assert len(calls) == 2


def test_label_map_path_is_not_part_of_cache_identity_when_labels_match(
    setup_data, tmp_path
):
    config, calls = setup_data
    load(config)
    label_map = tmp_path / "same_labels.json"
    label_map.write_text(
        json.dumps({"tor-chat.pcap": "Chat", "tor-video.pcap": "Video"})
    )
    config.pcap_options["label_map"] = str(label_map)
    load(config)
    assert len(calls) == 2
    assert len(list(Path(config.cache_path).rglob("*.npz"))) == 1


def test_sha256_detects_same_size_same_mtime_changes(setup_data):
    import os

    config, calls = setup_data
    config.pcap_options["fingerprint"] = "sha256"
    load(config)
    path = Path(config.pcap_path) / "tor-chat.pcap"
    previous = path.stat()
    path.write_bytes(b"X" * previous.st_size)
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    load(config)
    assert calls.count("tor-chat.pcap") == 2
    assert calls.count("tor-video.pcap") == 1


def test_nagle_accepts_single_packet_minimum_flow(setup_data):
    config, _ = setup_data
    config.tcp_aug_config.simulate_nagle = True
    config.tcp_aug_config.drop_seq_len = 1
    output = load(config)
    assert output[1].shape[1:] == (1, 3, 30)
    assert np.isfinite(output[1]).all()


def test_population_counts_from_same_cache_for_train_and_test(setup_data):
    config, calls = setup_data
    config.pcap_train_fraction = 0.8
    config.pcap_split_seed = 2026
    config.ds_split = "train"
    train, train_ids, counts = pc.load_pcap_dataset(
        config, (3, 30), return_flow_ids=True, return_population_counts=True
    )
    assert counts == {1: 4, 6: 4}
    assert {c: len(a) for c, a in train.items()} == {1: 3, 6: 3}
    config.ds_split = "test"
    test, test_ids, test_counts = pc.load_pcap_dataset(
        config, (3, 30), return_flow_ids=True, return_population_counts=True
    )
    assert test_counts == counts
    assert {c: len(a) for c, a in test.items()} == {1: 1, 6: 1}
    for c in counts:
        assert not set(train_ids[c]) & set(test_ids[c])
    assert len(calls) == 2  # Raw PCAP cache is shared between the two views.


def test_validate_episode_uses_classwise_support_query_capacities():
    cfg = SimpleNamespace(
        use_label_subset=[0, 1],
        pcap_support_per_class={0: 4, 1: 2},
        pcap_query_per_class={0: 3, 1: 2},
        balanced_batches=True,
        pcap_train_fraction=0.8,
    )
    model = SimpleNamespace(num_labels=2)
    data = {
        0: np.zeros((7, 3, 32), dtype=np.float32),
        1: np.zeros((4, 3, 32), dtype=np.float32),
    }
    pc.validate_episode(cfg, model, data)

    data[1] = np.zeros((3, 3, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="Per-class PCAP episode pools are too small"):
        pc.validate_episode(cfg, model, data)


def test_only_native_darkflow_backend_is_accepted(setup_data):
    config, calls = setup_data
    load(config)
    with pytest.raises(ValueError, match="Only the native DarkFlow parser"):
        pc._validate_pcap_options(pc.PcapOptions(parser_backend="scapy"))
    assert pc._raw_parse_options(pc.PcapOptions())["parser_backend"] == "darkflow"
    assert len(calls) == 2


def test_view_skips_bad_capture_and_records_it(setup_data, monkeypatch, caplog):
    config, _ = setup_data

    def native_reader(path, options):
        if "chat" in path.name:
            raise pc.PcapReadError("corrupt record at offset 24: invalid length")
        return FakeFlowReader(records(), options)

    monkeypatch.setattr(pc, "_native_flow_reader", native_reader)
    result = load(config)
    assert set(result) == {6}
    cache = Path(config.cache_path)
    assert len(list(cache.rglob("*.sqlite3"))) == 1
    view = next(cache.rglob("*.npz"))
    with np.load(view, allow_pickle=False) as stored:
        meta = json.loads(str(stored["metadata"].item()))
    assert meta["statistics"]["skipped_pcap_files"] == 1
    assert meta["skipped_pcaps"][0]["path"] == "tor-chat.pcap"
    assert "tor-chat.pcap" not in meta["statistics"]["per_pcap_flows"]
    monkeypatch.setattr(pc, "_native_flow_reader", lambda *a, **k: pytest.fail("view hit decoded PCAP"))
    caplog.clear()
    np.testing.assert_array_equal(load(config)[6], result[6])
    assert "[PCAP ERROR SKIP] tor-chat.pcap" in caplog.text


def test_val_and_test_splits_never_include_augmented_views(setup_data, monkeypatch):
    import numpy as np

    config, _calls = setup_data
    monkeypatch.setattr(
        pc,
        "_native_flow_reader",
        lambda path, options: FakeFlowReader(records(nflows=10, npackets=8), options),
    )
    config.pcap_train_fraction = 0.8
    config.pcap_split_seed = 2026
    config.val_fraction = 0.1

    for split in ("val", "test"):
        config.ds_split = split
        config.tcp_aug_config.simulate_packet_shift = False
        clean = load(config)[1]
        config.tcp_aug_config.simulate_packet_shift = True
        augmented_enabled = load(config)[1]
        np.testing.assert_array_equal(clean, augmented_enabled)


def test_single_min_flow_packets_environment_override_is_applied(setup_data, monkeypatch):
    config, _calls = setup_data
    config.tcp_aug_config.drop_seq_len = 5
    monkeypatch.setenv("MIN_FLOW_PACKETS", "9")
    with pytest.raises(ValueError, match="No transport flow"):
        load(config)
