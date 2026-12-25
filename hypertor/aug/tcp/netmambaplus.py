"""Native NetMamba+ sequence encoding and support-only TCP augmentation."""
import numpy as np

from hypertor.sequence_time import chronological_sequence, packet_iat_us
from hypertor.aug.tcp.tor import TCPAugmentationConfig, TCPSequenceSimulator

L = 20
MTU = 1500


def native_sequence(lengths, iat, size_key):
    """Equivalent to upstream process_bi_flow_data, including its clipped padding."""
    lengths = np.asarray(lengths, dtype=np.float64)[:L]
    iat = np.asarray(iat, dtype=np.float64)[:L]
    if (
        len(lengths) != len(iat)
        or not len(iat)
        or not np.isfinite(lengths).all()
        or not np.isfinite(iat).all()
        or (iat < 0).any()
    ):
        raise ValueError("invalid raw size/IAT")
    shift = MTU if size_key == "signed_sizes" else 0
    values = lengths if shift else np.abs(lengths)
    # Upstream pads with PAD_ID (+MTU for signed sizes), then clips to MTU or 2*MTU.
    size = np.full(L, MTU + shift, dtype=np.float32)
    size[: len(values)] = np.clip(values + shift, 0, MTU + shift)
    times = np.ones(L, dtype=np.float32)
    times[: len(iat)] = 1.0 - 1.0 / (2.0 + iat)
    return size, times


def native_sequence_from_raw(raw, size_key):
    """Encode size and IAT from raw timestamps, not an already encoded IAT."""
    seq, _ = chronological_sequence(raw)
    seq = seq[:, seq[0] != 0]
    return native_sequence(seq[0] * seq[1], packet_iat_us(seq[2]) / 1e6, size_key)


def support_views(raw, headers, protocols, clean_sizes, clean_iat, size_key, args):
    """Produce temporary views of TCP supports only; never modify cached rows."""
    cfg = TCPAugmentationConfig(
        simulate_nagle=args.nagle, simulate_packet_shift=args.shift,
        simulate_packet_loss=args.loss, target_seq_len=L, drop_seq_len=5,
    )
    simulator = TCPSequenceSimulator(cfg)
    sizes = np.repeat(clean_sizes[:, None, :], args.ft_aug_variants, axis=1)
    times = np.repeat(clean_iat[:, None, :], args.ft_aug_variants, axis=1)
    for i in np.flatnonzero(protocols):
        for v in range(args.ft_aug_variants):
            seq = simulator.augment_tcp_sequence(raw[i], tcp_header_bytes=headers[i])
            sizes[i, v], times[i, v] = native_sequence_from_raw(seq, size_key)
    return sizes, times
