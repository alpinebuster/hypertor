"""Byte-modality replay must consume ordinals assigned by native DarkFlow."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hypertor.core import pcap_cache as pc
from darkflow_fakes import FakeFlowReader, FakeFrameReader, PacketRecord, make_native_batches


class BytePacket:
    def __init__(self, ordinal, timestamp_ns, length):
        self.index = ordinal
        self.time = timestamp_ns / 1_000_000_000
        self._length = length

    def __len__(self):
        return self._length


def records():
    return [
        PacketRecord(0, flags=2, src="10.0.0.1", dst="10.0.0.2", sport=1234, dport=443),
        PacketRecord(1000, flags=0x10, src="10.0.0.2", dst="10.0.0.1", sport=443, dport=1234),
        PacketRecord(2000, protocol=17, src="10.0.0.1", dst="10.0.0.2", sport=1235, dport=53),
        PacketRecord(3000, flags=4, src="10.0.0.1", dst="10.0.0.2", sport=1234, dport=443),
        PacketRecord(4000, flags=2, src="10.0.0.1", dst="10.0.0.2", sport=1234, dport=443),
        PacketRecord(5000, flags=0x10, src="10.0.0.2", dst="10.0.0.1", sport=443, dport=1234),
    ]


def build(tmp_path, monkeypatch, options=None):
    source = tmp_path / "capture.pcap"
    source.write_bytes(b"synthetic capture for native-flow test")
    options = options or pc.PcapOptions(packet_limit=2, include_udp=True)
    flows, _stats, _counts, frames = make_native_batches(records(), options)
    holder = {}

    def native_reader(path, opts):
        reader = FakeFlowReader(records(), opts)
        holder["reader"] = reader
        return reader

    monkeypatch.setattr(pc, "_native_flow_reader", native_reader)
    monkeypatch.setattr(
        pc,
        "_load_darkflow_flow_native",
        lambda: SimpleNamespace(
            FrameReader=lambda _path: FakeFrameReader(frames)
        ),
    )
    monkeypatch.setattr(
        pc,
        "_scapy_packet_from_frame",
        lambda linktype, frame, timestamp_ns: BytePacket(
            int.from_bytes(frame[:8], "little"), timestamp_ns, len(frame)
        ),
    )
    database = tmp_path / "raw.sqlite3"
    pc._extract_to_sqlite(source, database, options, pc._raw_cache_identity(
        tmp_path, {"path": source.name, **pc._stat(source)}, options
    ))
    return source, database, options


def test_byte_replay_uses_darkflow_flow_ids_and_original_frames(tmp_path, monkeypatch):
    source, database, _options = build(tmp_path, monkeypatch)

    def encode(flow, raw, prefix, lengths, times):
        assert flow.identity == 0
        assert flow.protocol == 6
        assert flow.full_n == 3
        assert raw.shape == (15, 2)
        assert [packet.index for packet in prefix] == [0, 1, 3]
        assert lengths == [100, 101]
        assert times == [0.0, 0.000001]
        return flow.identity, flow.protocol, flow.full_n, raw.shape[1]

    assert pc._replay_selected_flows(
        source, database, {0}, encode
    ) == {0: (0, 6, 3, 2)}


def test_replay_rejects_mismatched_native_flow_statistics(tmp_path, monkeypatch):
    source, database, options = build(tmp_path, monkeypatch)
    with pc._read_db(database) as db:
        identity = json.loads(db.execute("SELECT json FROM meta").fetchone()[0])
    with pytest.raises(RuntimeError, match="Invalid DarkFlow replay metadata"):
        pc._replay_darkflow_selected(
            source,
            database,
            {0},
            lambda *args: None,
            options,
            identity,
            {0: (3, 999_000, 6)},
        )


def test_replay_rejects_previous_flow_abi_cache(tmp_path, monkeypatch):
    source, database, _options = build(tmp_path, monkeypatch)
    with pc._read_db(database) as db:
        identity = json.loads(db.execute("SELECT json FROM meta").fetchone()[0])
    identity["raw_cache_version"] = pc.RAW_CACHE_VERSION - 1
    with pc._write_db(database) as db:
        db.execute("UPDATE meta SET json=?", (pc._json(identity),))

    with pytest.raises(RuntimeError, match="Outdated raw cache"):
        pc._replay_selected_flows(source, database, {0}, lambda *args: None)


def test_hypertor_exposes_only_darkflow_for_flow_extraction():
    options = pc.PcapOptions()
    assert options.parser_backend == "darkflow"
    assert pc._raw_parse_options(options)["parser_backend"] == "darkflow"
    with pytest.raises(ValueError, match="native DarkFlow"):
        pc._validate_pcap_options(
            pc.dataclasses.replace(options, parser_backend="scapy")
        )
    with pytest.raises(ValueError, match="Only native DarkFlow"):
        pc.sequence_source_from_manifest("scapy", [{
            "flow_mode": "darkflow",
            "parser_backend": "darkflow",
            "fallback_reason": None,
        }])


def test_scapy_is_declared_only_for_the_two_byte_modalities():
    root = Path(__file__).resolve().parents[1]
    netmamba = (root / "data/exps/NetMamba/netmamba_byte_tor.py").read_text()
    netmambaplus = (root / "data/exps/NetMambaPlus/prepare_netmambaplus_tor.py").read_text()
    assert '"pcap_backend": "darkflow"' in netmamba
    assert '"byte_backend": "scapy"' in netmamba
    assert '"byte_source": "scapy_frame_decoder"' in netmamba
    assert 'BYTE_BACKEND = "scapy"' in netmambaplus
    assert '"byte_backend": BYTE_BACKEND' in netmambaplus
    assert '"byte_source": "scapy_frame_decoder"' in netmambaplus
