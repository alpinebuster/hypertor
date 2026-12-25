"""Extreme timestamp packet filtering and native cache integrity."""
import dataclasses
import json
import struct
from types import SimpleNamespace

import pytest

from hypertor.core import pcap_cache as pc
from test_cic_flow_partition import pkt
from test_darkflow_native import _cache_test_flow, _collect_native_flows, _identity, _native_module, _pcap, _tcp

NS = 10**9
NORMAL = 1_500_000_000 * NS  # 2017
OLD = 915_148_800 * NS       # 1999
FUTURE = 2_208_988_800 * NS  # 2040


def test_timestamp_reference_is_independent_of_first_record_and_preserves_month_span():
    times = [OLD, NORMAL, NORMAL + NS, NORMAL + 34 * pc.TIMESTAMP_DAY_NS, FUTURE]
    day, first = pc._timestamp_reference(times)
    assert first == NORMAL
    assert pc._trusted_packet_time(OLD, day) == (OLD, True)
    assert pc._trusted_packet_time(FUTURE, day) == (FUTURE, True)
    assert pc._trusted_packet_time(times[3], day) == (times[3], False)
    assert pc._timestamp_reference([]) == (None, None)
    with pytest.raises(pc.PcapReadError, match="Ambiguous PCAP timestamp eras"):
        pc._timestamp_reference([OLD, NORMAL])


def test_stream_buffers_only_prefix_and_never_redecodes():
    from decimal import Decimal
    times = [OLD] + [NORMAL] * 4095 + [FUTURE, NORMAL + NS, NORMAL + 2*NS]
    consumed = []
    def source():
        for i, ns in enumerate(times):
            consumed.append(i)
            yield SimpleNamespace(time=Decimal(ns) / NS, ordinal=i)
    stream = pc._buffered_timestamp_packets(source())
    first = next(stream)
    assert first[0].ordinal == 0
    assert len(consumed) == pc.TIMESTAMP_REFERENCE_PACKETS == 4096
    assert first[2:] == (NORMAL // pc.TIMESTAMP_DAY_NS, NORMAL)
    remaining = list(stream)
    assert [first[1]] + [row[1] for row in remaining] == times
    assert [first[0].ordinal] + [row[0].ordinal for row in remaining] == list(range(len(times)))
    assert consumed == list(range(len(times)))


@pytest.mark.parametrize('times', [[], [NORMAL], [OLD, NORMAL, NORMAL]])
def test_stream_short_or_empty_capture(times):
    from decimal import Decimal
    source = (SimpleNamespace(time=Decimal(ns) / NS) for ns in times)
    assert [r[1] for r in pc._buffered_timestamp_packets(source)] == times


@pytest.mark.parametrize('times', [
    [OLD]*4096 + [NORMAL]*4097,
    [NORMAL]*4095 + [NORMAL-150*pc.TIMESTAMP_DAY_NS] + [NORMAL+100*pc.TIMESTAMP_DAY_NS]*4097,
])
def test_stream_rejects_changed_classification_even_if_prefix_had_majority(times):
    from decimal import Decimal
    source = (SimpleNamespace(time=Decimal(ns) / NS) for ns in times)
    with pytest.raises(pc.TimestampReferenceError, match='Unstable PCAP timestamp reference'):
        list(pc._buffered_timestamp_packets(source))


def test_stream_rejects_ambiguous_prefix():
    from decimal import Decimal
    source = (SimpleNamespace(time=Decimal(ns) / NS) for ns in [OLD, NORMAL])
    with pytest.raises(pc.TimestampReferenceError, match='Ambiguous PCAP timestamp eras'):
        list(pc._buffered_timestamp_packets(source))


def test_timestamp_reference_failure_is_not_decoder_fallback(tmp_path):
    def fail():
        raise RuntimeError('Unstable PCAP timestamp reference: prefix changed')
    with pytest.raises(pc.TimestampReferenceError) as error:
        pc._read_native_capture(tmp_path/'test.pcap', fail)
    assert pc._darkflow_fallback_reason(error.value) is None


def test_unstable_reference_never_publishes_cache(tmp_path):
    pytest.importorskip('scapy.all')
    backend = 'scapy'
    source = tmp_path/'unstable.pcap'
    # First 4096 records all in the wrong era, then a larger normal era.
    # At least one early flow is finalized before the EOF rejection.
    arp = b"\0" * 12 + b"\x08\x06" + b"\0" * 28
    frames = [(OLD, _tcp(flags=2)), (OLD+NS, _tcp(flags=4))]
    frames += [(OLD+2*NS, arp)]*4094 + [(NORMAL, arp)]*4097
    _pcap(source, [(ns-1_700_000_000*NS, f) for ns,f in frames])
    options = pc.PcapOptions(parser_backend=backend, packet_limit=5)
    output = tmp_path/'raw.sqlite3'
    with pytest.raises(pc.TimestampReferenceError, match='Unstable PCAP timestamp reference'):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert not output.exists()
    assert not list(tmp_path.glob('*.sqlite.tmp'))


@pytest.mark.parametrize('backend', ['scapy','darkflow'])
def test_prefix_boundary_preserves_exact_ordinals(tmp_path, backend):
    if backend == 'darkflow':
        _native_module()
    else:
        pytest.importorskip('scapy.all')
    arp = b"\0" * 12 + b"\x08\x06" + b"\0" * 28
    # Cross the 4096 boundary with an active flow. Padding makes this cross
    # native capture-reader refill boundaries as well.
    padding = b"\0"*512
    frames = [(NORMAL, arp+padding)]*4095
    frames += [(NORMAL, _tcp(flags=2)), (NORMAL+NS, _tcp(flags=16)),
               (NORMAL+2*NS, _tcp(flags=4))]
    source = _pcap(tmp_path/'boundary.pcap', [(ns-1_700_000_000*NS, f) for ns,f in frames])
    options = pc.PcapOptions(parser_backend=backend, packet_limit=5)
    db = tmp_path/'raw.sqlite3'
    pc._extract_to_sqlite(source, db, options, _identity(source, options))
    with pc._read_db(db) as conn:
        assert conn.execute('SELECT id,packet_count FROM flow_stats').fetchall() == [(4095,3)]
        stats = json.loads(conn.execute('SELECT json FROM capture_stats').fetchone()[0])
        assert stats['packet_count'] == len(frames)
        if backend == 'darkflow':
            blob = conn.execute('SELECT ordinals FROM native_flow_meta').fetchone()[0]
            assert struct.unpack('<QQQ', blob) == (4095,4096,4097)


def _records():
    def packet(ns, **kw):
        return dataclasses.replace(pkt(0, **kw), time_ns=ns)
    # A has a bad leading SYN. B has a bad record after its prefix is full.
    # C has a bad late tail after export. D is healthy. Retain every good record.
    return [packet(OLD, port=10001, flags=2, seq=10),
            packet(NORMAL, port=10002, flags=2, seq=20),
            packet(NORMAL + NS, port=10001),
            packet(NORMAL + 2*NS, port=10002),
            packet(NORMAL + 3*NS, port=10004, flags=2, seq=40),
            packet(FUTURE, port=10002),
            packet(NORMAL + 4*NS, port=10004),
            packet(NORMAL + 5*NS, port=10002, flags=4),
            packet(NORMAL + 6*NS, port=10002, flags=2, seq=21),
            packet(NORMAL + 7*NS, port=10004),
            packet(NORMAL + 8*NS, port=10002),
            packet(NORMAL + 9*NS, port=10003, flags=2, seq=30),
            packet(NORMAL + 10*NS, port=10003, flags=4),
            packet(OLD, port=10003),
            packet(NORMAL + 11*NS, port=10003, flags=2, seq=31),
            packet(NORMAL + 12*NS, port=10003),
            packet(NORMAL + 13*NS, port=10004)]


@pytest.mark.parametrize("idle_timeout,expected", [(5, [(1,3), (2,1), (4,3), (8,2), (11,2), (14,2), (16,1)]),
                                                    (30, [(1,3), (2,1), (4,4), (8,2), (11,2), (14,2)])])
def test_scapy_excludes_only_outlier_packets_and_replays(tmp_path, monkeypatch, idle_timeout, expected):
    records = _records()
    def decode(path, capture=None, *, with_native=False, **kwargs):
        reference, first = pc._timestamp_reference(r.time_ns for r in records)
        for ordinal, original in enumerate(records):
            ns, outlier = pc._trusted_packet_time(original.time_ns, reference)
            pc._update_capture_stats(capture, original.time_ns, outlier=outlier)
            packet = dataclasses.replace(original, ordinal=ordinal, time_ns=ns, timestamp_outlier=outlier)
            native = SimpleNamespace(time=original.time_ns / NS)
            # len(native) is used only for retained prefixes.
            class Frame:
                time = native.time
                def __len__(self): return 60
            yield (packet, Frame()) if with_native else packet
    monkeypatch.setattr(pc, '_iter_packet_records', decode)
    source = tmp_path / 'chat.pcap'; source.write_bytes(b'synthetic')
    options = pc.PcapOptions(parser_backend='scapy', packet_limit=1, idle_timeout=idle_timeout)
    db = tmp_path / 'raw.sqlite3'
    pc._extract_to_sqlite(source, db, options, _identity(source, options))
    with pc._read_db(db) as conn:
        assert conn.execute('SELECT id,packet_count FROM flow_stats ORDER BY id').fetchall() == expected
        assert conn.execute('SELECT id FROM flows ORDER BY id').fetchall() == [(fid,) for fid, _ in expected]
        stats = json.loads(conn.execute('SELECT json FROM capture_stats').fetchone()[0])
    assert stats['timestamp_outlier_packet_count'] == 3
    assert stats['timestamp_quarantined_flow_count'] == 0
    assert stats['timestamp_quarantined_packet_count'] == 0
    assert stats['timestamp_excluded_transport_packet_count'] == 3
    assert stats['accepted_packet_count'] == 14
    assert stats['discarded_continuation_packet_count'] == 0
    assert stats['decoded_transport_packet_count'] == 17
    assert stats['last_ns'] - stats['first_ns'] == 13*NS
    assert pc._replay_selected_flows(source, db, {fid for fid, _ in expected}, lambda f,*args:f.full_n) == dict(expected)


def test_native_cache_removes_previously_exported_id_in_all_tables(tmp_path, monkeypatch):
    class Reader:
        timestamp_outlier_packet_count = 0
        timestamp_quarantined_flow_ids = []
        discarded_continuation_packet_count = 0
        def __init__(self): self.i = 0
        def read_batch(self):
            self.i += 1
            if self.i == 1:
                return [_cache_test_flow(0,80)], (5,5,100000,104000,0,0), False
            self.timestamp_outlier_packet_count = 1
            self.timestamp_quarantined_flow_ids = [0]
            return [_cache_test_flow(5,120)], (10,10,100000,104000,1,1000), True
    monkeypatch.setattr(pc, '_native_flow_reader', lambda *args: Reader())
    source = tmp_path / 'chat.pcap'; source.write_bytes(b'synthetic')
    db = tmp_path / 'raw.sqlite3'; options = pc.PcapOptions(packet_limit=5)
    pc._extract_to_sqlite(source, db, options, _identity(source, options))
    with pc._read_db(db) as conn:
        for table in ('flows','flow_stats','native_flow_meta'):
            assert conn.execute(f'SELECT id FROM {table}').fetchall() == [(5,)]
        stats = json.loads(conn.execute('SELECT json FROM capture_stats').fetchone()[0])
    assert stats['timestamp_quarantined_flow_count'] == 1
    assert stats['timestamp_quarantined_packet_count'] == 5
    assert stats['accepted_packet_count'] == 5
    assert stats['decoded_transport_packet_count'] == 10


def _write_real_capture(path):
    frames = []
    for r in _records():
        frame = bytearray(_tcp(flags=r.flags, seq=r.sequence))
        struct.pack_into('!H', frame, 34, r.sport)
        frames.append((r.time_ns - 1_700_000_000*NS, bytes(frame)))
    return _pcap(path, frames)


def test_real_capture_excludes_only_outlier_packets(tmp_path):
    pytest.importorskip('scapy.all')
    backend = 'scapy'
    source = _write_real_capture(tmp_path/'time.pcap')
    options = pc.PcapOptions(parser_backend=backend, packet_limit=1)
    db = tmp_path/'raw.sqlite3'
    pc._extract_to_sqlite(source, db, options, _identity(source, options))
    with pc._read_db(db) as conn:
        assert conn.execute('SELECT id,packet_count FROM flow_stats ORDER BY id').fetchall() == [(1,3),(2,1),(4,4),(8,2),(11,2),(14,2)]
        stats = json.loads(conn.execute('SELECT json FROM capture_stats').fetchone()[0])
    assert stats['timestamp_quarantined_flow_count'] == 0
    assert stats['timestamp_excluded_transport_packet_count'] == 3
    assert stats['timestamp_outlier_packet_count'] == 3


def test_late_native_reference_failure_removes_provisional_cache(tmp_path, monkeypatch):
    class Reader:
        discarded_continuation_packet_count = 0
        def __init__(self): self.calls = 0
        def read_batch(self):
            self.calls += 1
            if self.calls == 1:
                return [_cache_test_flow(0, 80)], (5, 5, NORMAL, NORMAL+NS, 0, 0), False
            raise RuntimeError('Unstable PCAP timestamp reference: changed at EOF')
    reader = Reader()
    monkeypatch.setattr(pc, '_native_flow_reader', lambda *args: reader)
    source = tmp_path/'fake.pcap'; source.write_bytes(b'fake')
    output = tmp_path/'raw.sqlite3'; options = pc.PcapOptions(packet_limit=5)
    with pytest.raises(pc.TimestampReferenceError, match='changed at EOF'):
        pc._extract_to_sqlite(source, output, options, _identity(source, options))
    assert reader.calls == 2
    assert not output.exists()
    assert not list(tmp_path.glob('*.sqlite.tmp'))


def test_stream_allows_median_shift_without_classification_change():
    from decimal import Decimal
    times = [NORMAL]*4096 + [NORMAL+34*pc.TIMESTAMP_DAY_NS]*4097 + [FUTURE]
    source = (SimpleNamespace(time=Decimal(ns) / NS) for ns in times)
    assert [row[1] for row in pc._buffered_timestamp_packets(source)] == times


def test_rolled_back_native_reader_uses_raw_capture_clock(tmp_path):
    # FLOW_API_VERSION=2 from the uploaded source does not implement
    # timestamp quarantine. Preserve its raw timestamps rather than asserting
    # a removed reader property or silently skipping the native integration.
    _native_module()
    source = _pcap(tmp_path / 'native-clock.pcap', [
        (OLD-1_700_000_000*NS, _tcp(flags=2)),
        (NORMAL-1_700_000_000*NS, _tcp(flags=16)),
        (NORMAL+NS-1_700_000_000*NS, _tcp(flags=4)),
    ])
    options = pc.PcapOptions()
    flows, stats = _collect_native_flows(pc._native_flow_reader(source, options))
    assert [(f[0], f[2], f[3], f[4], f[5]) for f in flows] == [
        (0, 1, OLD//1000, OLD//1000, 'Active Timeout'),
        (1, 2, NORMAL//1000, (NORMAL+NS)//1000, 'TCP Reset'),
    ]
    assert stats[:4] == (3, 3, OLD, NORMAL+NS)
    assert pc._raw_parse_options(options)['timestamp_policy'] == 'native-capture-clock-v1'


def test_missing_valid_prefix_fails_without_guessing_reference():
    from decimal import Decimal
    records = [SimpleNamespace(time=None)] * pc.TIMESTAMP_REFERENCE_PACKETS
    records.append(SimpleNamespace(time=Decimal(NORMAL) / NS))
    with pytest.raises(pc.TimestampReferenceError, match='no valid timestamps in prefix'):
        list(pc._buffered_timestamp_packets(records))


def test_real_scapy_skips_malformed_time_and_outlier_rst(tmp_path):
    pytest.importorskip('scapy.all')
    path = tmp_path / 'bad-fraction.pcap'
    frames = [(0, _tcp(flags=2)), (1000, _tcp(flags=16)),
              (2000, _tcp(flags=4)), (3000, _tcp(flags=16)),
              (4000, _tcp(flags=16)), (5000, _tcp(flags=4))]
    _pcap(path, frames)
    data = bytearray(path.read_bytes())
    # Corrupt the third timestamp fraction, but leave its complete record intact.
    third = 24 + sum(16 + len(frame) for _, frame in frames[:2])
    struct.pack_into('<I', data, third + 4, 1_000_000_000)
    # Also corrupt the fourth record's date by decades, not its record framing.
    fourth = third + 16 + len(frames[2][1])
    struct.pack_into('<I', data, fourth, 915_148_800)
    path.write_bytes(data)
    options = pc.PcapOptions(parser_backend='scapy')
    db = tmp_path / 'raw.sqlite3'
    pc._extract_to_sqlite(path, db, options, _identity(path, options))
    with pc._read_db(db) as conn:
        assert conn.execute('SELECT id,packet_count FROM flow_stats').fetchall() == [(0,4)]
        stats = json.loads(conn.execute('SELECT json FROM capture_stats').fetchone()[0])
    assert stats['packet_count'] == 6 and stats['accepted_packet_count'] == 4
    assert stats['timestamp_invalid_packet_count'] == 1
    assert stats['timestamp_excluded_transport_packet_count'] == 1
    assert stats['timestamp_outlier_packet_count'] == 2
    assert pc._load_sequence(db, 0)[2].tolist() == [0, 1, 4, 5]
    actual = pc._replay_selected_flows(path, db, {0}, lambda f, raw, *_: raw[2].tolist())
    assert actual == {0: [0, 1, 4, 5]}
