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
    actual = module.metarocketc_feature_view(pc._normalize_features(raw)[None, None])[0, 0]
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
