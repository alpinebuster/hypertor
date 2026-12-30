"""Verify clean byte/sequence encoders without using Scapy in production.

The optional reference cases call the vendored upstream functions directly.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import struct

import numpy as np
import pytest

from hypertor.core import pcap_cache as pc
from hypertor.core.native_bytes import decode_frame_byte_view, encode_packet_bytes
from hypertor.aug.tcp.netmambaplus import upstream_capture_sequence
from darkflow_fakes import PacketRecord, FakeFlowReader, FakeFrameReader
from test_netmamba_byte_layout import _ipv4_tcp, _ipv6_tcp, _ethernet

ROOT = Path(__file__).resolve().parents[1]
NM = ROOT / "data/exps/NetMamba"
PLUS = ROOT / "data/exps/NetMambaPlus"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def view(frame, index=0, ts=0):
    return decode_frame_byte_view(index, ts, 1, len(frame), frame)


def test_original_hex_replacement_and_padding():
    # One-byte payload also occurs in the header; an odd-nibble occurrence
    # is removed too. The old transport-boundary slice cannot reproduce this.
    ip = _ipv4_tcp(b"\x45")
    packet = view(_ethernet(ip))
    masked = ip[:12] + bytes(8) + ip[20:]
    expected = bytes.fromhex(masked.hex().replace("45", "")[:160].ljust(160, "0"))
    encoded = encode_packet_bytes(packet, header_bytes=80, payload_bytes=240, zero_ip=True)
    assert encoded == expected + b"\x45" + bytes(239)
    padding = b"\x11\x22\x33"
    no_raw = view(_ethernet(_ipv4_tcp(b"")) + padding)
    encoded = encode_packet_bytes(no_raw, header_bytes=80, payload_bytes=80)
    assert encoded[40:43] == padding
    with_raw = view(_ethernet(_ipv4_tcp(b"abc")) + padding)
    encoded = encode_packet_bytes(with_raw, header_bytes=80, payload_bytes=80)
    assert encoded[80:86] == b"abc" + padding


def test_dns_message_stays_in_header():
    dns = bytes.fromhex("123401000001000000000000") + b"\x07example\x03com\x00\x00\x01\x00\x01"
    ip = bytearray(_ipv4_tcp(b""))[:20]
    udp = struct.pack("!HHHH", 12345, 53, len(dns) + 8, 0)
    ip[9] = 17
    ip[2:4] = struct.pack("!H", 20 + len(udp) + len(dns))
    packet = view(_ethernet(bytes(ip) + udp + dns))
    encoded = encode_packet_bytes(packet, header_bytes=80, payload_bytes=80)
    assert encoded[28:28 + len(dns)] == dns
    assert encoded[80:] == bytes(80)


def test_plus_capture_length_direction_and_nanosecond_iat():
    frames = [_ethernet(_ipv4_tcp(b"abc")),
              _ethernet(_ipv4_tcp(b"xyz", src="198.51.100.2", dst="192.0.2.1")),
              _ethernet(_ipv4_tcp(b"abc"))]
    times = [1_700_000_000_000_000_000, 1_700_000_000_000_001_600,
             1_700_000_000_000_000_400]
    packets = [view(f, i, t) for i, (f, t) in enumerate(zip(frames, times))]
    lengths = list(map(len, frames))
    for zero in (False, True):
        sizes, iat = upstream_capture_sequence(packets, lengths, times, "signed_sizes", zero_ip_port=zero, seq_len=20)
        assert sizes[:3].tolist() == [1500 + lengths[0], 1500 + (lengths[1] if zero else -lengths[1]), 1500 + lengths[2]]
        expected = np.array([1 / (1 + 1 / (1 + d)) for d in (0, 0.000002, -0.000001)], dtype=np.float32)
        np.testing.assert_array_equal(iat[:3], expected)
        assert (sizes[3:] == 3000).all() and (iat[3:] == 1).all()


def test_paired_cache_build_and_reuse(tmp_path, monkeypatch):
    """Exercise both actual adapters, SQLite cache and native ABI replay."""
    nm = load(NM / "netmamba_byte_tor.py")
    plus = load(PLUS / "prepare_netmambaplus_tor.py")
    trainer = load(PLUS / "netmambaplus_tor.py")
    root = tmp_path / "pcaps"
    root.mkdir()
    for name in ("BROWSING.pcap", "CHAT.pcap"):
        (root / name).write_bytes(name.encode())
    records = []
    frames = []
    # Ten flows, each 12 frames, with the first timestamp not the minimum.
    for flow in range(10):
        for i in range(12):
            ts = 1_700_000_000_000_000_000 + flow * 100_000 + (i - (2 if i == 1 else 0)) * 1000
            sport = 10000 + flow
            frame = _ethernet(_ipv4_tcp(bytes([0x41 + i]) * 3, sport=sport))
            records.append(PacketRecord(ts, sport=sport, src="192.0.2.1", dst="198.51.100.2", dport=443, length=len(frame)-14, flags=0x10))
            frames.append((len(frames), ts, 1, len(frame), frame))

    monkeypatch.setattr(pc, "_native_flow_reader", lambda path, opts: FakeFlowReader(records, opts))
    monkeypatch.setattr(pc, "_load_darkflow_flow_native", lambda: SimpleNamespace(FrameReader=lambda _: FakeFrameReader(dict(enumerate(frames)))))
    args = nm.parser().parse_args(["--data-pcap-dir", str(root), "--cache-dir", str(tmp_path / "cache"), "--dataset", "sc", "--k-shot", "1", "--q-query", "1", "--capacity-val-fraction", "0", "--val-episodes", "0"])
    train, test, key, meta = nm.prepare_data(args)
    assert len(train[0]) == 8 and len(test[0]) == 2
    assert test[0].shape == (2, 1600)
    cached = nm.prepare_data(args)
    assert cached[2] == key
    np.testing.assert_array_equal(test[0], cached[1][0])
    # Run Plus CLI's actual parser and cache path, not just isolated make_encoder.
    output = tmp_path / "plus.npz"
    monkeypatch.setattr("sys.argv", [str(PLUS / "prepare_netmambaplus_tor.py"), "--hypertor-root", str(ROOT), "--data-pcap-dir", str(root), "--cache-dir", str(tmp_path / "cache"), "--dataset", "sc", "--k-shot", "1", "--q-query", "1", "--output", str(output)])
    plus.main()
    paired = trainer.load_data(output)
    assert paired["bytes"].shape == (4, 1600)
    assert (paired["bytes"][:, 9*160:10*160] != 0).any(axis=1).all()
    assert (paired["sizes"][:, :12] == 1500 + len(frames[0][4])).all()
    assert (paired["sizes"][:, 12:] == 3000).all()
    assert (paired["intervals"][:, 1] < .5).all()
    assert meta["split_manifest"]["test"] == paired["meta"]["split_manifest"]["test"]
    before = output.stat().st_mtime_ns
    plus.main()
    assert output.stat().st_mtime_ns == before


@pytest.mark.parametrize("version", [4, 6])
def test_vendored_scapy_reference(version):
    scapy = pytest.importorskip("scapy.all")
    original_nm = load(NM / "dataset/dataset_common.py")
    original_plus = load(PLUS / "dataset_scripts/dataset_mm_bi_common.py")
    debias = load(PLUS / "dataset_scripts/dataset_json_common.py")
    for payload in (b"", b"hello", b"\x45", b"\x00\x11" * 150):
        ip = _ipv4_tcp(payload) if version == 4 else _ipv6_tcp(payload)
        frame = _ethernet(ip, 0x0800 if version == 4 else 0x86dd)
        packet = view(frame)
        original = scapy.Ether(frame)
        if version == 4:
            header, raw = original_nm.raw_packet_to_string(original.copy())
            assert encode_packet_bytes(packet, header_bytes=80, payload_bytes=240, ipv4_only=True, zero_ip=True) == bytes.fromhex(header + raw)
        else:
            assert encode_packet_bytes(packet, header_bytes=80, payload_bytes=240, ipv4_only=True, zero_ip=True) == bytes(320)
        for zero in (False, True):
            ref = original.copy()
            if zero:
                debias.zero_ip_port([ref])
            header, raw = original_plus.get_packet_feature(ref, 80, 80, True)
            assert encode_packet_bytes(packet, header_bytes=80, payload_bytes=80, zero_ip=zero, zero_ports=zero) == bytes(header + raw)
