"""Scapy-compatible IP header/payload byte extraction over DarkFlow frames.

The original NetMamba byte encoder serializes the IP layer, removes the Scapy
``Raw`` payload from that serialization, and independently truncates/pads the
header and payload.  NetMamba+ uses the same split with a shorter payload
window.  This module reproduces that byte layout directly from the original
capture frames returned by DarkFlow's native FrameReader; no Scapy objects or
per-packet Python dissection are required.

The native parser matches the ordinary IP/TCP/UDP byte layout without
constructing packet objects. Application-specific dissectors may recognize a
different Raw layer; this is not a general replacement for every dissector.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NativePacketView:
    ordinal: int
    timestamp_ns: int
    linktype: int
    wirelen: int
    ip_version: int
    protocol: int
    ip_packet: bytes
    header: bytes
    payload: bytes
    transport_offset: int | None

    @property
    def source_ip(self) -> bytes:
        return self.ip_packet[12:16] if self.ip_version == 4 else self.ip_packet[8:24]


def _network_payload(frame: bytes, linktype: int) -> tuple[int, int] | None:
    """Return (network protocol, offset) using the PCAP link-layer type."""
    linktype = int(linktype)
    if linktype == 1:  # DLT_EN10MB
        if len(frame) < 14:
            return None
        ether_type = int.from_bytes(frame[12:14], "big")
        offset = 14
        while ether_type in (0x8100, 0x88A8, 0x9100):
            if len(frame) < offset + 4:
                return None
            ether_type = int.from_bytes(frame[offset + 2 : offset + 4], "big")
            offset += 4
    elif linktype == 113:  # DLT_LINUX_SLL (v1)
        if len(frame) < 16:
            return None
        ether_type = int.from_bytes(frame[14:16], "big")
        offset = 16
    elif linktype == 276:  # DLT_LINUX_SLL2
        if len(frame) < 20:
            return None
        ether_type = int.from_bytes(frame[0:2], "big")
        offset = 20
    elif linktype in (101, 228, 229):  # DLT_RAW / DLT_IPV4 / DLT_IPV6
        if not frame:
            return None
        version = frame[0] >> 4
        ether_type = 0x0800 if version == 4 else 0x86DD if version == 6 else 0
        offset = 0
    elif linktype in (0, 108):  # DLT_NULL / DLT_LOOP
        if len(frame) < 5:
            return None
        family_le = int.from_bytes(frame[:4], "little")
        family_be = int.from_bytes(frame[:4], "big")
        family = family_le if family_le in (2, 10, 24, 28, 30) else family_be
        ether_type = 0x0800 if family == 2 else 0x86DD if family in (10, 24, 28, 30) else 0
        offset = 4
    elif linktype in (9, 50):  # DLT_PPP / DLT_PPP_SERIAL
        offset = 0
        if len(frame) >= 2 and frame[:2] == b"\xff\x03":
            offset = 2
        if len(frame) >= offset + 2:
            ppp_protocol = int.from_bytes(frame[offset : offset + 2], "big")
            offset += 2
            ether_type = 0x0800 if ppp_protocol == 0x0021 else 0x86DD if ppp_protocol == 0x0057 else 0
        elif len(frame) >= 1:
            ppp_protocol = frame[0]
            offset = 1
            ether_type = 0x0800 if ppp_protocol == 0x21 else 0x86DD if ppp_protocol == 0x57 else 0
        else:
            return None
    else:
        return None

    if ether_type not in (0x0800, 0x86DD):
        return None
    return ether_type, offset

def _complete_dns_message(data: bytes) -> bool:
    """Recognize a complete ordinary DNS message (including compressed names)."""
    if len(data) < 12:
        return False
    counts = [int.from_bytes(data[i:i + 2], "big") for i in (4, 6, 8, 10)]
    if sum(counts) > len(data):
        return False
    offset = 12

    def name_end(pos):
        while pos < len(data):
            n = data[pos]
            pos += 1
            if n == 0:
                return pos
            if n & 0xc0 == 0xc0:
                if pos < len(data) and ((n & 0x3f) << 8 | data[pos]) < pos - 1:
                    return pos + 1
                return None
            if n > 63 or pos + n > len(data):
                return None
            pos += n
        return None

    for count, question in ((counts[0], True), (sum(counts[1:]), False)):
        for _ in range(count):
            end = name_end(offset)
            fixed = 4 if question else 10
            if end is None or end + fixed > len(data):
                return False
            offset = end + fixed
            if not question:
                offset += int.from_bytes(data[end + 8:end + 10], "big")
                if offset > len(data):
                    return False
    return offset == len(data)


def _raw_transport_payload(packet, protocol, transport_offset, payload, padding=b""):
    # DNS is one common application dissector loaded by the original encoder.
    # Only classify a complete DNS message; truncated data remains Raw.
    if transport_offset is not None and protocol in (6, 17):
        ports = (int.from_bytes(packet[transport_offset:transport_offset + 2], "big"),
                 int.from_bytes(packet[transport_offset + 2:transport_offset + 4], "big"))
        if 53 in ports or (protocol == 17 and 5353 in ports):
            if protocol == 6:
                if len(payload) >= 2 and int.from_bytes(payload[:2], "big") == len(payload) - 2:
                    if _complete_dns_message(payload[2:]):
                        return b""
            elif _complete_dns_message(payload):
                return b""
    # bytes(Raw) includes its descendant Padding layer, if present.
    return payload + padding if payload else b""


def _ipv4_view(
    packet: bytes,
    ordinal: int,
    timestamp_ns: int,
    linktype: int,
    wirelen: int,
) -> NativePacketView | None:
    if len(packet) < 20 or packet[0] >> 4 != 4:
        return None
    ihl = (packet[0] & 0x0F) * 4
    if ihl < 20 or len(packet) < ihl:
        return None
    total_length = int.from_bytes(packet[2:4], "big")
    if total_length < ihl:
        return None
    ip_packet = packet[: min(total_length, len(packet))]
    protocol = int(ip_packet[9])
    fragment = int.from_bytes(ip_packet[6:8], "big") & 0x1FFF

    transport_offset: int | None = None
    if fragment:
        # Non-initial fragments are exposed by Scapy as Raw immediately after IP.
        payload_offset = ihl
    elif protocol == 6:  # TCP
        transport_offset = ihl
        if len(ip_packet) < ihl + 20:
            return None
        tcp_length = (ip_packet[ihl + 12] >> 4) * 4
        if tcp_length < 20 or ihl + tcp_length > len(ip_packet):
            return None
        payload_offset = ihl + tcp_length
    elif protocol == 17:  # UDP
        transport_offset = ihl
        if len(ip_packet) < ihl + 8:
            return None
        udp_length = int.from_bytes(ip_packet[ihl + 4 : ihl + 6], "big")
        if udp_length < 8:
            return None
        payload_offset = ihl + 8
        # UDP's declared length bounds its Raw payload; preserve IP bytes separately.
        payload_end = min(len(ip_packet), ihl + udp_length)
        raw_payload = ip_packet[payload_offset:payload_end]
        return NativePacketView(
            ordinal,
            timestamp_ns,
            linktype,
            wirelen,
            4,
            protocol,
            packet,
            ip_packet[:payload_offset],
            _raw_transport_payload(ip_packet, protocol, transport_offset, raw_payload, packet[payload_end:]),
            transport_offset,
        )
    elif protocol == 1:  # ICMPv4
        if len(ip_packet) < ihl + 8:
            return None
        payload_offset = min(len(ip_packet), ihl + (20 if ip_packet[ihl] in (13, 14) else 12 if ip_packet[ihl] in (17, 18) else 8))
    else:
        # For protocols without a decoded transport layer, Scapy's Raw layer
        # starts directly after the IPv4 header.
        payload_offset = ihl

    return NativePacketView(
        ordinal,
        timestamp_ns,
        linktype,
        wirelen,
        4,
        protocol,
        packet,
        ip_packet[:payload_offset],
        _raw_transport_payload(ip_packet, protocol, transport_offset,
                               ip_packet[payload_offset:], packet[len(ip_packet):]),
        transport_offset,
    )


def _ipv6_icmp_header_length(packet: bytes, offset: int) -> int:
    if len(packet) < offset + 1:
        return 0
    icmp_type = packet[offset]
    # Fixed fields of the common ICMPv6 messages supported by Scapy.
    return {
        1: 8,   # Destination Unreachable
        2: 8,   # Packet Too Big
        3: 8,   # Time Exceeded
        4: 8,   # Parameter Problem
        128: 8, # Echo Request
        129: 8, # Echo Reply
        133: 8, # Router Solicitation
        134: 16, # Router Advertisement
        135: 24, # Neighbor Solicitation
        136: 24, # Neighbor Advertisement
        137: 40, # Redirect
    }.get(icmp_type, 4)


def _ipv6_view(
    packet: bytes,
    ordinal: int,
    timestamp_ns: int,
    linktype: int,
    wirelen: int,
) -> NativePacketView | None:
    if len(packet) < 40 or packet[0] >> 4 != 6:
        return None
    payload_length = int.from_bytes(packet[4:6], "big")
    total_length = 40 + payload_length if payload_length else len(packet)
    ip_packet = packet[: min(total_length, len(packet))]
    next_header = int(ip_packet[6])
    offset = 40
    non_initial_fragment = False

    # Walk the extension headers understood by the IPv6 packet decoder.
    for _ in range(16):
        if next_header in (0, 43, 60, 135, 139, 140):
            if len(ip_packet) < offset + 2:
                return None
            extension_length = (int(ip_packet[offset + 1]) + 1) * 8
            if extension_length < 8 or len(ip_packet) < offset + extension_length:
                return None
            next_header = int(ip_packet[offset])
            offset += extension_length
            continue
        if next_header == 44:  # Fragment
            if len(ip_packet) < offset + 8:
                return None
            fragment_field = int.from_bytes(
                ip_packet[offset + 2 : offset + 4], "big"
            )
            non_initial_fragment = bool((fragment_field >> 3) & 0x1FFF)
            next_header = int(ip_packet[offset])
            offset += 8
            if non_initial_fragment:
                break
            continue
        if next_header == 51:  # Authentication Header
            if len(ip_packet) < offset + 2:
                return None
            extension_length = (int(ip_packet[offset + 1]) + 2) * 4
            if extension_length < 8 or len(ip_packet) < offset + extension_length:
                return None
            next_header = int(ip_packet[offset])
            offset += extension_length
            continue
        break
    else:
        return None

    transport_offset: int | None = None
    if non_initial_fragment:
        payload_offset = offset
    elif next_header == 6:  # TCP
        transport_offset = offset
        if len(ip_packet) < offset + 20:
            return None
        tcp_length = (ip_packet[offset + 12] >> 4) * 4
        if tcp_length < 20 or len(ip_packet) < offset + tcp_length:
            return None
        payload_offset = offset + tcp_length
    elif next_header == 17:  # UDP
        transport_offset = offset
        if len(ip_packet) < offset + 8:
            return None
        udp_length = int.from_bytes(ip_packet[offset + 4 : offset + 6], "big")
        if udp_length < 8:
            return None
        payload_offset = offset + 8
        payload_end = min(len(ip_packet), offset + udp_length)
        raw_payload = ip_packet[payload_offset:payload_end]
        return NativePacketView(
            ordinal,
            timestamp_ns,
            linktype,
            wirelen,
            6,
            next_header,
            packet,
            ip_packet[:payload_offset],
            _raw_transport_payload(ip_packet, next_header, transport_offset, raw_payload, packet[payload_end:]),
            transport_offset,
        )
    elif next_header == 58:  # ICMPv6
        icmp_length = _ipv6_icmp_header_length(ip_packet, offset)
        if icmp_length <= 0 or len(ip_packet) < offset + icmp_length:
            return None
        payload_offset = offset + icmp_length
    elif next_header in (50, 59):  # ESP / No Next Header
        payload_offset = len(ip_packet)
    else:
        # Unknown upper-layer protocols are represented as Raw by Scapy.
        payload_offset = offset

    return NativePacketView(
        ordinal,
        timestamp_ns,
        linktype,
        wirelen,
        6,
        next_header,
        packet,
        ip_packet[:payload_offset],
        _raw_transport_payload(ip_packet, next_header, transport_offset,
                               b"" if next_header == 58 and not non_initial_fragment
                               and ip_packet[offset] in (128, 129) else ip_packet[payload_offset:],
                               packet[len(ip_packet):]),
        transport_offset,
    )


def decode_frame_byte_view(
    ordinal: int,
    timestamp_ns: int,
    linktype: int,
    wirelen: int,
    frame: bytes,
) -> NativePacketView | None:
    """Decode the IP/Raw byte boundary for one original DarkFlow frame."""
    network = _network_payload(bytes(frame), int(linktype))
    if network is None:
        return None
    ether_type, offset = network
    packet = bytes(frame)[offset:]
    if ether_type == 0x0800:
        return _ipv4_view(packet, ordinal, timestamp_ns, linktype, wirelen)
    return _ipv6_view(packet, ordinal, timestamp_ns, linktype, wirelen)


def encode_packet_bytes(
    packet: NativePacketView | None,
    *,
    header_bytes: int,
    payload_bytes: int,
    ipv4_only: bool = False,
    zero_ip: bool = False,
    zero_ports: bool = False,
) -> bytes:
    """Return the original encoder's fixed-width header||payload byte block."""
    if header_bytes < 0 or payload_bytes < 0:
        raise ValueError("header_bytes and payload_bytes must be non-negative")
    total = header_bytes + payload_bytes
    if packet is None or (ipv4_only and packet.ip_version != 4):
        return bytes(total)

    header = bytearray(packet.ip_packet)
    if zero_ip:
        if packet.ip_version == 4 and len(header) >= 20:
            header[12:20] = b"\x00" * 8
        elif packet.ip_version == 6 and len(header) >= 40:
            header[8:40] = b"\x00" * 32

    if (
        zero_ports
        and packet.protocol in (6, 17)
        and packet.transport_offset is not None
        and packet.transport_offset + 4 <= len(header)
    ):
        start = packet.transport_offset
        header[start : start + 4] = b"\x00" * 4

    # Match the original hex-string replace, not merely removing a suffix.
    # Padding stays in the IP serialization unless it belongs to Raw.
    # An identical payload pattern
    # in a header is removed too. Checksums from the capture are preserved.
    if packet.payload:
        header_hex = header.hex().replace(packet.payload.hex(), "")
        header_part = bytes.fromhex(header_hex[:2 * header_bytes].ljust(2 * header_bytes, "0"))
    else:
        header_part = bytes(header[:header_bytes]).ljust(header_bytes, b"\x00")
    payload_part = packet.payload[:payload_bytes].ljust(payload_bytes, b"\x00")
    return header_part + payload_part
