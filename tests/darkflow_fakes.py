"""Pure-Python test doubles for the native DarkFlow FlowReader/FrameReader ABI.

These helpers are fixtures only. Production extraction always calls the Rust
extension; the Python reference below is not imported by HyperTor runtime code.
"""
from __future__ import annotations

import dataclasses
from collections import defaultdict
from types import SimpleNamespace

import numpy as np


@dataclasses.dataclass(frozen=True)
class PacketRecord:
    time_ns: int
    version: int = 4
    protocol: int = 6
    src: str = "10.0.0.1"
    dst: str = "10.0.0.2"
    sport: int = 10000
    dport: int = 443
    length: int = 60
    flags: int = 0x10
    sequence: int = 1
    window: int = 4096
    ttl: int = 64
    df: int = 0
    mf: int = 0
    tcp_header_bytes: int = 40
    acknowledgment: int = 0
    payload_length: int = 0
    ordinal: int | None = None
    sweep_ns: int | None = None


@dataclasses.dataclass
class _Flow:
    identity: int
    origin: tuple[str, int]
    first_ns: int
    last_ns: int
    protocol: int
    sequence_first_us: int | None = None
    highest_ack: dict = dataclasses.field(default_factory=dict)
    fin_expected: dict = dataclasses.field(default_factory=dict)
    full_n: int = 0


def feature_row(flow: _Flow, packet: PacketRecord) -> list[float]:
    now = packet.time_ns // 1000
    if flow.sequence_first_us is None:
        flow.sequence_first_us = now
    return [
        1 if (packet.src, packet.sport) == flow.origin else -1,
        packet.length,
        max(0, now - flow.sequence_first_us),
        *(int(bool(packet.flags & mask)) for mask in (1, 2, 4, 8, 16, 32, 64, 128)),
        packet.window,
        packet.ttl,
        packet.df,
        packet.mf,
    ]


def _flow_events(packets, options):
    active = {}
    next_check = None
    second = 1_000_000_000

    def expired(flow, now_ns):
        now_us = now_ns // 1000

        def elapsed(start_ns):
            start_us = start_ns // 1000
            return min(max(0, now_us - start_us), 2**63 - 1) // 1_000_000

        return (
            elapsed(flow.first_ns) > options.active_timeout
            or elapsed(flow.last_ns) > options.idle_timeout
        )

    def acknowledges(ack, expected):
        return ack is not None and ((ack - expected) & 0xFFFFFFFF) < 0x80000000

    for ordinal, packet in enumerate(packets):
        allowed = (6, 17, 1, 58) if options.include_udp else (6,)
        if packet.protocol not in allowed:
            continue
        now = packet.time_ns // 1000 * 1000
        sweep = packet.sweep_ns
        if packet.ordinal is None and (next_check is None or now >= next_check):
            sweep = now
            next_check = now + 5 * second
        if sweep is not None:
            for key, old in list(active.items()):
                if expired(old, sweep):
                    del active[key]
                    yield old, None, None

        src = (packet.src, packet.sport)
        dst = (packet.dst, packet.dport)
        key = (packet.version, packet.protocol, *sorted((src, dst)))
        tcp = packet.protocol == 6
        syn_ack = tcp and packet.flags & 0x12 == 0x12
        flow = active.get(key)
        if flow is not None and expired(flow, now):
            del active[key]
            yield flow, None, None
            flow = None
        if flow is None:
            flow = _Flow(
                packet.ordinal if packet.ordinal is not None else ordinal,
                dst if syn_ack else src,
                now,
                now,
                packet.protocol,
            )
            active[key] = flow
        flow.first_ns = min(flow.first_ns, now)
        flow.last_ns = max(flow.last_ns, now)
        flow.full_n += 1
        yield flow, packet, None
        if tcp:
            if packet.flags & 16:
                prev = flow.highest_ack.get(src)
                if prev is None or acknowledges(packet.acknowledgment, prev):
                    flow.highest_ack[src] = packet.acknowledgment
            if packet.flags & 1:
                flow.fin_expected.setdefault(
                    dst,
                    (packet.sequence + packet.payload_length + 1) & 0xFFFFFFFF,
                )
            if packet.flags & 4 or (
                len(flow.fin_expected) == 2
                and all(
                    acknowledges(flow.highest_ack.get(endpoint), expected)
                    for endpoint, expected in flow.fin_expected.items()
                )
            ):
                del active[key]
                yield flow, None, None

    for flow in active.values():
        yield flow, None, None


def make_native_batches(records, options):
    """Return the ABI-5 flow tuples, capture stats and raw-frame table."""
    # Give every capture record its own ordinal even when a test deliberately
    # reuses the same immutable PacketRecord instance (e.g. a SYN retransmit).
    records = [
        dataclasses.replace(packet, ordinal=ordinal)
        if packet.ordinal is None else packet
        for ordinal, packet in enumerate(records)
    ]
    states = {}
    for flow, packet, _ in _flow_events(records, options):
        if packet is not None:
            state = states.setdefault(
                flow.identity,
                {"flow": flow, "packets": [], "first_packet": packet},
            )
            state["packets"].append(packet)
        else:
            states.setdefault(
                flow.identity,
                {"flow": flow, "packets": [], "first_packet": None},
            )

    record_ordinals = {id(packet): ordinal for ordinal, packet in enumerate(records)}
    flows = []
    for fid, state in sorted(states.items()):
        flow = state["flow"]
        packets = state["packets"]
        if not packets:
            continue
        first_packet = state["first_packet"]
        if (first_packet.src, first_packet.sport) == flow.origin:
            endpoints = (
                first_packet.src,
                first_packet.sport,
                first_packet.dst,
                first_packet.dport,
            )
        else:
            endpoints = (
                first_packet.dst,
                first_packet.dport,
                first_packet.src,
                first_packet.sport,
            )
        retained = packets[: options.packet_limit]
        matrix = np.asarray(
            [feature_row(flow, packet) for packet in retained],
            dtype="<f8",
        ).T
        first_us = flow.sequence_first_us
        last_us = packets[-1].time_ns // 1000
        # Packet sequence storage is capped by packet_limit, but raw replay
        # retains at least the first five capture ordinals for byte models.
        all_ordinals = [
            packet.ordinal if packet.ordinal is not None else record_ordinals[id(packet)]
            for packet in packets[: min(flow.full_n, max(options.packet_limit, 5))]
        ]
        header_bytes = bytes(packet.tcp_header_bytes for packet in retained)
        flows.append(
            (
                fid,
                flow.protocol,
                endpoints,
                flow.full_n,
                int(first_us),
                int(last_us),
                "eof",
                matrix.tobytes(order="C"),
                header_bytes,
                np.asarray(all_ordinals, dtype="<u8").tobytes(),
            )
        )

    accepted = sum(flow[3] for flow in flows)
    timestamps = [packet.time_ns // 1000 * 1000 for packet in records]
    regressions = sum(
        current < previous for previous, current in zip(timestamps, timestamps[1:])
    )
    max_backward = max(
        (previous - current for previous, current in zip(timestamps, timestamps[1:]) if current < previous),
        default=0,
    )
    stats = (
        len(records),
        accepted,
        min(timestamps, default=0),
        max(timestamps, default=0),
        regressions,
        max_backward,
    )
    protocol_counts = tuple(
        sum(flow[3] for flow in flows if flow[1] == protocol)
        for protocol in (6, 17, 1, 58)
    )
    frames = {}
    for ordinal, packet in enumerate(records):
        actual_ordinal = packet.ordinal if packet.ordinal is not None else ordinal
        timestamp_ns = (packet.time_ns // 1000) * 1000
        # First eight bytes encode the ordinal for test-only Scapy-frame fakes.
        frame = int(actual_ordinal).to_bytes(8, "little") + bytes(
            [actual_ordinal & 0xFF]
        ) * (92 + actual_ordinal)
        frames[int(actual_ordinal)] = (
            int(actual_ordinal),
            int(timestamp_ns),
            1,
            len(frame),
            frame,
        )
    return flows, stats, protocol_counts, frames


class FakeFlowReader:
    def __init__(self, records, options):
        flows, stats, protocol_counts, frames = make_native_batches(records, options)
        self._flows = flows
        self._stats = stats
        self._frames = frames
        self.protocol_packet_counts = protocol_counts
        self.discarded_continuation_packet_count = 0
        self.truncated_tail_offset = None
        self.pending_flow_counts = (0, 0, 0, 0)
        self._done = False

    def read_batch(self, _max_flows):
        if self._done:
            return [], self._stats, True
        self._done = True
        return self._flows, self._stats, True

    def frame_reader(self):
        return FakeFrameReader(self._frames)


class FakeFrameReader:
    def __init__(self, frames):
        self._frames = frames

    def read_selected(self, ordinals):
        return [self._frames[int(ordinal)] for ordinal in ordinals]


def install_fake_native(monkeypatch, pc, records):
    """Patch only the native ABI boundary; production code remains Rust-only."""
    records = list(records)
    holder = {}

    def flow_reader(path, options):
        reader = FakeFlowReader(records, options)
        holder["reader"] = reader
        return reader

    monkeypatch.setattr(pc, "_native_flow_reader", flow_reader)
    monkeypatch.setattr(
        pc,
        "_load_darkflow_flow_native",
        lambda: SimpleNamespace(
            FrameReader=lambda _path: holder["reader"].frame_reader()
        ),
    )
    return holder
