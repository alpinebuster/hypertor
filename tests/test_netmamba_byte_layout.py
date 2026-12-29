import ipaddress
import struct

from hypertor.core.native_bytes import decode_frame_byte_view, encode_packet_bytes


def _ethernet(payload, ethertype=0x0800, vlan=False):
    ethernet = b"\x00" * 12 + struct.pack("!H", 0x8100 if vlan else ethertype)
    if vlan:
        ethernet += struct.pack("!HH", 7, ethertype)
    return ethernet + payload


def _ipv4_tcp(payload=b"payload", src="192.0.2.1", dst="198.51.100.2", sport=12345, dport=443):
    tcp = struct.pack("!HHIIHHHH", sport, dport, 1, 2, 5 << 12 | 0x18, 4096, 0, 0)
    total = 20 + len(tcp) + len(payload)
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total,
        1,
        0,
        64,
        6,
        0,
        ipaddress.IPv4Address(src).packed,
        ipaddress.IPv4Address(dst).packed,
    )
    return ip + tcp + payload


def _ipv6_tcp(payload=b"payload", src="2001:db8::1", dst="2001:db8::2", sport=23456, dport=443):
    tcp = struct.pack("!HHIIHHHH", sport, dport, 1, 2, 5 << 12 | 0x18, 4096, 0, 0)
    ip = struct.pack(
        "!IHBB16s16s",
        6 << 28,
        len(tcp) + len(payload),
        6,
        64,
        ipaddress.IPv6Address(src).packed,
        ipaddress.IPv6Address(dst).packed,
    )
    return ip + tcp + payload


def test_netmamba_ipv4_layout_zeros_addresses_but_preserves_ports_and_payload():
    frame = _ethernet(_ipv4_tcp())
    packet = decode_frame_byte_view(3, 1234, 1, len(frame), frame)
    assert packet is not None
    assert packet.ip_version == 4
    assert packet.protocol == 6
    assert packet.header[20:24] == struct.pack("!HH", 12345, 443)
    assert packet.payload == b"payload"

    encoded = encode_packet_bytes(
        packet,
        header_bytes=80,
        payload_bytes=240,
        ipv4_only=True,
        zero_ip=True,
        zero_ports=False,
    )
    assert len(encoded) == 320
    assert encoded[12:20] == bytes(8)
    assert encoded[20:24] == struct.pack("!HH", 12345, 443)
    assert encoded[80:87] == b"payload"


def test_netmambaplus_ipv6_layout_zeros_addresses_and_ports():
    frame = _ethernet(_ipv6_tcp(), ethertype=0x86DD)
    packet = decode_frame_byte_view(4, 5678, 1, len(frame), frame)
    assert packet is not None
    assert packet.ip_version == 6
    assert packet.transport_offset == 40
    assert packet.payload == b"payload"

    encoded = encode_packet_bytes(
        packet,
        header_bytes=80,
        payload_bytes=80,
        ipv4_only=False,
        zero_ip=True,
        zero_ports=True,
    )
    assert len(encoded) == 160
    assert encoded[8:40] == bytes(32)
    assert encoded[40:44] == bytes(4)
    assert encoded[80:87] == b"payload"


def test_ipv4_udp_and_vlan_frames_keep_the_raw_payload_boundary():
    payload = b"dns-query"
    udp = struct.pack("!HHHH", 5353, 53, 8 + len(payload), 0)
    total = 20 + len(udp) + len(payload)
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total,
        2,
        0,
        64,
        17,
        0,
        ipaddress.IPv4Address("192.0.2.10").packed,
        ipaddress.IPv4Address("192.0.2.53").packed,
    )
    frame = _ethernet(ip + udp + payload, vlan=True)
    packet = decode_frame_byte_view(5, 999, 1, len(frame), frame)
    assert packet is not None
    assert packet.protocol == 17
    assert packet.payload == payload
    assert packet.transport_offset == 20

    encoded = encode_packet_bytes(
        packet,
        header_bytes=80,
        payload_bytes=80,
        zero_ip=True,
        zero_ports=True,
    )
    assert encoded[20:24] == bytes(4)
    assert encoded[80:89] == payload


def test_netmamba_ipv6_packets_map_to_zero_rows_like_upstream():
    frame = _ethernet(_ipv6_tcp(), ethertype=0x86DD)
    packet = decode_frame_byte_view(6, 1000, 1, len(frame), frame)
    encoded = encode_packet_bytes(
        packet,
        header_bytes=80,
        payload_bytes=240,
        ipv4_only=True,
        zero_ip=True,
    )
    assert encoded == bytes(320)


def test_invalid_and_non_ip_frames_are_not_decoded():
    assert decode_frame_byte_view(0, 0, 1, 10, b"\x00" * 10) is None
    frame = _ethernet(b"not-an-ip-packet", ethertype=0x0806)
    assert decode_frame_byte_view(0, 0, 1, len(frame), frame) is None
