"""Feature-only regressions; no model training or GPU dependencies."""
import importlib.util
from pathlib import Path
import struct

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


@pytest.mark.parametrize('endian,magic,limit', [('<', b'\xd4\xc3\xb2\xa1', 1_000_000), ('>', b'\xa1\xb2\x3c\x4d', 1_000_000_000)])
@pytest.mark.parametrize('bad', ['length', 'fraction', 'truncated'])
def test_corrupt_classic_pcap_stops_before_scapy_decodes(tmp_path, endian, magic, limit, bad):
    path = tmp_path / 'capture.pcap'
    header = magic + struct.pack(endian + 'HHIIII', 2, 4, 0, 0, 65535, 1)
    record = struct.pack(endian + 'IIII', 100, 0, 4, 4) + b'data'
    if bad == 'length':
        invalid = struct.pack(endian + 'IIII', 0, 0, 2_000_000, 2_000_000)
    elif bad == 'fraction':
        invalid = struct.pack(endian + 'IIII', 0, limit, 4, 4) + b'data'
    else:
        invalid = struct.pack(endian + 'IIII', 0, 0, 40, 40) + b'data'
    path.write_bytes(header + record + invalid)
    class Reader:
        def __init__(self, stream):
            self.f = stream
            self.endian = endian
            self.nano = limit == 1_000_000_000
            self.decoded = 0
        def __next__(self):
            self.decoded += 1
            assert self.decoded == 1, 'unsafe record was handed to Scapy'
            self.f.read(20)
            return 'valid'
    capture = {}
    with path.open('rb') as stream:
        stream.seek(24)
        reader = Reader(stream)
        assert list(pc._checked_scapy_packets(path, reader, capture)) == ['valid']
        assert reader.decoded == 1
    assert capture['prefix_only']
    assert capture.get('corrupt_record_offset', capture.get('truncated_tail_offset')) == 44


def test_scapy_can_skip_invalid_timestamp_fraction_without_losing_following_records(tmp_path):
    from decimal import Decimal
    from types import SimpleNamespace

    path = tmp_path / 'fraction.pcap'
    header = struct.pack('<IHHIIII', 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    def record(sec, fraction):
        return struct.pack('<IIII', sec, fraction, 4, 4) + b'data'
    path.write_bytes(header + record(100, 2) + record(99, 1_000_000) + record(100, 7))
    class Reader:
        endian = '<'
        nano = False
        def __init__(self, stream):
            self.f = stream
        def __next__(self):
            sec, fraction, _, _ = struct.unpack('<IIII', self.f.read(16))
            assert fraction < 1_000_000
            self.f.read(4)
            return SimpleNamespace(time=Decimal(sec) + Decimal(fraction) / 1_000_000)
    with path.open('rb') as stream:
        stream.seek(24)
        records = list(pc._buffered_timestamp_packets(
            pc._checked_scapy_packets(path, Reader(stream), drop_bad_timestamps=True)))
    assert [r[1] for r in records] == [100_000_002_000, None, 100_000_007_000]
    assert records[1][0] is pc._INVALID_TIMESTAMP_PACKET
    assert records[0][2:] == records[2][2:]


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
