"""Feature-only regressions; no model training or GPU dependencies."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hypertor.core import pcap_cache as pc


def test_metarocketc_iat_is_inverted_not_differenced_twice():
    path = Path(__file__).resolve().parents[1] / 'data/exps/MetaRockETC/feature_views.py'
    spec = importlib.util.spec_from_file_location('metarocketc_view', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = np.zeros((pc.LEN_FEATURES, 6))
    raw[0, :5] = [1, -1, 1, -1, 1]
    raw[1, :5] = [40, 120, 60, 100, 80]
    raw[2, :5] = [0, 10_000, 30_000, 35_000, 65_000]
    # MeTaRockETC builds its own two-channel view directly from the raw cache;
    # it must not consume HyperTor's signed/log-normalized model channels.
    actual = module.metarocketc_feature_view(raw, seq_len=6)
    np.testing.assert_allclose(actual[0], [40, -120, 60, -100, 80, 0])
    np.testing.assert_allclose(actual[1], [0, .01, .02, .005, .03, 0], rtol=2e-6)


def test_scapy_is_confined_to_selected_raw_byte_frames():
    assert hasattr(pc, "_scapy_packet_from_frame")
    assert not hasattr(pc, "_iter_scapy_packet_records")
    assert not hasattr(pc, "_flow_events")
    scapy = pytest.importorskip("scapy.all")
    packet = scapy.Ether()/scapy.IP()/scapy.TCP()
    decoded = pc._scapy_packet_from_frame(
        1, bytes(packet), 1_700_000_000_123_000_000
    )
    assert decoded.haslayer(scapy.IP)
    assert decoded.haslayer(scapy.TCP)
    assert int(float(decoded.time) * 1_000_000) == 1_700_000_000_123_000


def test_regressing_timestamps_keep_original_time_and_packet_alignment():
    from hypertor.sequence_time import chronological_sequence, packet_iat_us
    raw = np.zeros((pc.LEN_FEATURES, 6), dtype=np.float64)
    raw[0, :5] = [1, -1, 1, -1, 1]
    raw[1, :5] = [40, 60, 80, 100, 120]
    raw[2, :5] = [0, 100, 80, 130, 80]
    headers = np.array([40, 44, 48, 52, 56, 0], dtype=np.uint8)
    original = raw.copy()
    view, aligned = chronological_sequence(raw, headers)
    np.testing.assert_array_equal(view[1], [40, 80, 120, 60, 100, 0])
    np.testing.assert_array_equal(view[2], [0, 80, 80, 100, 130, 0])
    np.testing.assert_array_equal(aligned, [40, 48, 56, 44, 52, 0])
    np.testing.assert_array_equal(packet_iat_us(view[2, :5]), [0, 80, 0, 20, 30])
    normalized = pc._normalize_features(raw)
    expected_signed_iat = np.log1p([0, 80, 0, 20, 30, 0]) / np.log1p(1e6)
    expected_signed_iat[3:5] *= -1
    np.testing.assert_allclose(normalized[2], expected_signed_iat)
    expected_signed_elapsed = np.log1p([0, 80, 80, 100, 130, 0]) / np.log1p(120e6)
    expected_signed_elapsed[3:5] *= -1
    np.testing.assert_allclose(normalized[1], expected_signed_elapsed)
    np.testing.assert_array_equal(raw, original)


def test_iat_is_recomputed_after_packet_loss_not_before(monkeypatch):
    from hypertor.aug.tcp.tor import TCPSequenceSimulator, TCPAugmentationConfig
    from hypertor.aug.tcp.netmambaplus import native_sequence_from_raw
    raw = np.zeros((pc.LEN_FEATURES, 5), dtype=np.float64)
    raw[0] = 1
    raw[1] = [40, 60, 80, 100, 120]
    raw[2] = [0, 100_000, 200_000, 400_000, 700_000]
    sim = TCPSequenceSimulator(TCPAugmentationConfig(simulate_packet_loss=True, target_seq_len=5, drop_seq_len=3))
    monkeypatch.setattr(sim, 'simulate_packet_loss', lambda seq: seq[:, [0, 2, 4]])
    augmented = sim.augment_tcp_sequence(raw)
    np.testing.assert_array_equal(augmented[2], [0, 200_000, 700_000, 0, 0])
    np.testing.assert_allclose(
        pc._normalize_features(augmented)[2],
        np.log1p([0, 200_000, 500_000, 0, 0]) / np.log1p(1e6),
    )
    _, times = native_sequence_from_raw(augmented, 'sizes')
    np.testing.assert_allclose(times[:3], 1-1/(2+np.array([0, .2, .5])))
    np.testing.assert_array_equal(times[3:], 1.)
