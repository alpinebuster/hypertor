import pytest

import numpy as np
import torch

from hypertor.aug.tcp.tor import TCPSequenceSimulator, TCPAugmentationConfig


@pytest.fixture
def dummy_data():
    """Create dummy TCP sequence data and labels"""
    base_features = np.array(
        [
            [1, -1, 1, 1, 1, 1, -1],  # pkt_dir_seq
            [1200, 1190, 1180, 1170, 1160, 1150, 1140],  # pkt_len_seq
            [0, 115135, 115158, 115177, 115359, 233595, 233616],  # pkt_usec_seq
            # ...
        ]
    )
    # features = np.expand_dims(base_features, axis=0)
    features = np.stack([base_features, base_features + 1000], axis=0)
    labels = np.array([0, 1])
    return features, labels


@pytest.fixture(
    params=[
        {
            "simulate_nagle": False,
            "simulate_packet_shift": False,
            "simulate_packet_loss": False,
            "simulate_packet_duplication": True,
            "max_rate": 0.5,
            "max_rtt": 0.01,
            "target_seq_len": 10,
        },
        {
            "simulate_nagle": False,
            "simulate_packet_shift": False,
            "simulate_packet_loss": True,
            "simulate_packet_duplication": False,
            "max_rate": 0.5,
            "max_rtt": 0.01,
            "target_seq_len": 10,
        },
        {
            "simulate_nagle": False,
            "simulate_packet_shift": True,
            "simulate_packet_loss": False,
            "simulate_packet_duplication": False,
            "max_rate": 0.5,
            "max_rtt": 0.01,
            "target_seq_len": 15,
        },
        {
            "simulate_nagle": True,
            "simulate_packet_shift": False,
            "simulate_packet_loss": False,
            "simulate_packet_duplication": False,
            "max_rate": 0.3,
            "max_rtt": 0.02,
            "target_seq_len": 20,
        },
        {
            "simulate_nagle": True,
            "simulate_packet_shift": True,
            "simulate_packet_loss": True,
            "simulate_packet_duplication": True,
            "max_rate": 0.3,
            "max_rtt": 0.02,
            "target_seq_len": 20,
        },
    ]
)
def simulator(dummy_data: tuple, request):
    features, labels = dummy_data
    """Create TCPSequenceSimulator instance with deterministic config"""
    cfg_kwargs = request.param
    # Fix seed for reproducibility
    config = TCPAugmentationConfig(seed=None, **cfg_kwargs)

    return TCPSequenceSimulator(config, features, labels)


def test_simulate(simulator: TCPSequenceSimulator):
    # simulator.data -> [num_samples, num_features, seq_len]
    assert simulator.data is not None
    res = simulator.augment_tcp_sequence(simulator.data[0])

    # This first packet in sequence is always keeped
    assert res[0][0] == simulator.data[0][0][0]


def test_tcp_augmentation_defaults_are_conservative_and_single_seed():
    config = TCPAugmentationConfig()
    assert config.simulation_seeds == (2026, 2026)
    assert config.target_seq_len == 32
    assert config.max_rate == pytest.approx(0.05)
    assert config.anomaly_probability == pytest.approx(0.01)


def test_nagle_accepts_short_flows_without_mutating_input():
    sequence = np.array(
        [
            [1, -1],
            [100, 200],
            [0, 10],
        ],
        dtype=np.int64,
    )
    simulator = TCPSequenceSimulator(
        TCPAugmentationConfig(simulate_nagle=True, target_seq_len=2)
    )

    one_packet = sequence[:, :1].copy()
    two_packets = sequence.copy()
    np.testing.assert_array_equal(
        simulator.simulate_nagle(one_packet, 1460), one_packet
    )
    np.testing.assert_array_equal(
        simulator.simulate_nagle(two_packets, 1460), two_packets
    )
    np.testing.assert_array_equal(sequence, two_packets)


def test_nagle_zero_rtt_consumes_every_packet():
    sequence = np.array(
        [
            [1, -1, 1, -1],
            [100, 200, 300, 400],
            [0, 10, 20, 30],
        ],
        dtype=np.int64,
    )
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(max_rtt=0, target_seq_len=4))

    result = simulator.simulate_nagle(sequence, 1460)
    assert result.shape[0] == sequence.shape[0]
    assert result.shape[1] == sequence.shape[1]
    np.testing.assert_array_equal(result, sequence)


def test_packet_duplication_zero_rate_is_identity():
    sequence = np.array(
        [
            [1, -1, 1, -1],
            [100, 200, 300, 400],
            [0, 10, 20, 30],
        ],
        dtype=np.int64,
    )
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(max_rate=0))

    result = simulator.simulate_packet_duplication(sequence)
    np.testing.assert_array_equal(result, sequence)


def test_packet_shift_zero_rate_is_identity_and_keeps_time_slots():
    sequence = np.array(
        [
            [1, -1, 1, -1, 1],
            [100, 200, 300, 400, 500],
            [0, 10, 20, 30, 40],
        ],
        dtype=np.int64,
    )
    no_shift = TCPSequenceSimulator(TCPAugmentationConfig(max_rate=0))
    np.testing.assert_array_equal(no_shift.simulate_packet_shift(sequence), sequence)

    shifted = TCPSequenceSimulator(
        TCPAugmentationConfig(max_rate=0.8, seed=0, target_seq_len=5)
    ).simulate_packet_shift(sequence)
    np.testing.assert_array_equal(shifted[2], sequence[2])
    assert not np.array_equal(shifted[[0, 1]], sequence[[0, 1]])
    assert shifted[0, 0] == sequence[0, 0]
    for row in (0, 1):
        assert sorted(shifted[row].tolist()) == sorted(sequence[row].tolist())


def test_single_packet_can_run_through_all_tcp_augmentations():
    sequence = np.array([[1], [1200], [0]], dtype=np.int64)
    simulator = TCPSequenceSimulator(
        TCPAugmentationConfig(
            simulate_nagle=True,
            simulate_packet_shift=True,
            simulate_packet_loss=True,
            simulate_packet_duplication=True,
            target_seq_len=4,
        )
    )

    result = simulator.augment_tcp_sequence(sequence)
    assert result.shape == (3, 4)
    np.testing.assert_array_equal(result[:, 0], sequence[:, 0])
    assert np.count_nonzero(result[0]) == 1


def test_tcp_config_rejects_invalid_simulation_parameters():
    with pytest.raises(ValueError, match="max_rate"):
        TCPAugmentationConfig(max_rate=1.0)
    with pytest.raises(ValueError, match="mss"):
        TCPAugmentationConfig(mss=0)
    with pytest.raises(ValueError, match="target_seq_len"):
        TCPAugmentationConfig(target_seq_len=0)
    with pytest.raises(ValueError, match="simulation_seeds"):
        TCPAugmentationConfig(simulation_seeds=(2026, 2000))


def _ip_sequence(lengths, times=None):
    seq = np.zeros((15, len(lengths)), dtype=np.float64)
    seq[0] = 1
    seq[1] = lengths
    seq[2] = np.arange(len(lengths)) * 10 if times is None else times
    seq[8] = 1  # ACK (data may also carry ACK)
    return seq


def test_nagle_does_not_coalesce_opposite_directions(monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(max_rtt=0.01))
    same_direction = _ip_sequence([100, 100, 100, 200])
    opposite_directions = same_direction.copy()
    opposite_directions[0, 3] = -1
    headers = np.full(4, 40)
    merged = simulator.simulate_nagle(same_direction, 1460, tcp_header_bytes=headers)
    split = simulator.simulate_nagle(opposite_directions, 1460, tcp_header_bytes=headers)
    assert merged.shape[1] == 3
    assert merged[1, 2] == 260  # 60+160 payload + 40 header
    assert merged[2, 2] == 30
    np.testing.assert_array_equal(split, opposite_directions)


def test_nagle_preserves_full_size_ack_control_and_unknown_packets(monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(max_rtt=0.01))
    seq = _ip_sequence([40, 40, 1500, 40, 100, 100, 100, 100, 100])
    seq[5, 4] = 1  # SYN barrier
    seq[7, 6] = 1  # PSH barrier
    headers = np.array([40, 40, 40, 40, 40, 40, 40, 0, 40])
    np.testing.assert_array_equal(
        simulator.simulate_nagle(seq, 1460, tcp_header_bytes=headers), seq
    )
    np.testing.assert_array_equal(simulator.simulate_nagle(seq, 1460), seq)


def test_nagle_uses_real_time_and_header_options(monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(max_rtt=0.01))
    seq = _ip_sequence([52, 52, 100, 200, 100], [0, 10, 20, 30, 1_000_000])
    result = simulator.simulate_nagle(seq, 1460, tcp_header_bytes=np.full(5, 52))
    np.testing.assert_array_equal(result[1], [52, 52, 248, 100])
    np.testing.assert_array_equal(result[2], [0, 10, 30, 1_000_000])
    # Different header lengths must not be combined.
    headers = np.array([52, 52, 52, 40, 52])
    np.testing.assert_array_equal(
        simulator.simulate_nagle(seq, 1460, tcp_header_bytes=headers), seq
    )


def test_nagle_does_not_split_or_exceed_mtu(monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(max_rtt=0.01))
    seq = _ip_sequence([52, 52, 800, 800, 1500])
    np.testing.assert_array_equal(
        simulator.simulate_nagle(seq, 1460, tcp_header_bytes=np.full(5, 52)), seq
    )


def test_augmentation_rejects_short_candidate_and_excludes_padding(monkeypatch):
    simulator = TCPSequenceSimulator(TCPAugmentationConfig(
        simulate_packet_loss=True, target_seq_len=8, drop_seq_len=5
    ))
    seq = np.pad(_ip_sequence([40, 40, 100, 100, 100]), ((0, 0), (0, 2)))
    def drop_all_but_first(x):
        assert x.shape[1] == 5
        return x[:, :1]
    monkeypatch.setattr(simulator, "simulate_packet_loss", drop_all_but_first)
    result = simulator.augment_tcp_sequence(seq)
    assert result.shape == (15, 8)
    np.testing.assert_array_equal(result[:, :5], seq[:, :5])
    assert not np.any(result[:, 5:])


def test_multi_flow_augmentation_uses_current_config_api():
    from hypertor.aug import fp_multi_flows

    config = TCPAugmentationConfig(num_newold_flows=3)
    assert fp_multi_flows.get_sim_name(config) == "none"
    assert config.num_newold_flows == 3


def test_packet_duplication_respects_small_max_rate():
    packet_count = 1000
    sequence = np.stack(
        [
            np.ones(packet_count, dtype=np.int64),
            np.full(packet_count, 100, dtype=np.int64),
            np.arange(packet_count, dtype=np.int64),
        ]
    )
    simulator = TCPSequenceSimulator(
        TCPAugmentationConfig(max_rate=0.01, seed=17, target_seq_len=packet_count)
    )

    result = simulator.simulate_packet_duplication(sequence)
    assert packet_count <= result.shape[1] <= packet_count + 50
    np.testing.assert_array_equal(result[:, 0], sequence[:, 0])
