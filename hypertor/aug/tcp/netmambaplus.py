"""Native NetMamba+ sequence encoding and support-only TCP augmentation."""
import numpy as np

from hypertor.sequence_time import chronological_sequence, packet_iat_us
from hypertor.aug.tcp.tor import TCPAugmentationConfig, TCPSequenceSimulator

DEFAULT_SEQUENCE_LENGTH = 20
MTU = 1500


def native_sequence(lengths, iat, size_key, seq_len=DEFAULT_SEQUENCE_LENGTH):
    """Equivalent to upstream process_bi_flow_data, including clipped padding."""
    seq_len = int(seq_len)
    if not 16 <= seq_len <= 1024:
        raise ValueError(f"seq_len must be in [16, 1024], got {seq_len}")
    lengths = np.asarray(lengths, dtype=np.float64)[:seq_len]
    iat = np.asarray(iat, dtype=np.float64)[:seq_len]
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
    size = np.full(seq_len, MTU + shift, dtype=np.float32)
    size[: len(values)] = np.clip(values + shift, 0, MTU + shift)
    times = np.ones(seq_len, dtype=np.float32)
    times[: len(iat)] = 1.0 - 1.0 / (2.0 + iat)
    return size, times


def native_sequence_from_raw(raw, size_key, seq_len=DEFAULT_SEQUENCE_LENGTH):
    """Encode size and IAT from raw timestamps, not an already encoded IAT."""
    seq, _ = chronological_sequence(raw)
    seq = seq[:, seq[0] != 0]
    return native_sequence(
        seq[0] * seq[1], packet_iat_us(seq[2]) / 1e6, size_key, seq_len=seq_len
    )


def support_views(
    raw, headers, protocols, clean_sizes, clean_iat, size_key, args
):
    """Produce temporary views of TCP supports only; never modify cached rows."""
    seq_len = int(getattr(args, "seqlen", DEFAULT_SEQUENCE_LENGTH))
    cfg = TCPAugmentationConfig(
        simulate_nagle=args.nagle,
        simulate_packet_shift=args.shift,
        simulate_packet_loss=args.loss,
        target_seq_len=seq_len,
        drop_seq_len=min(5, seq_len),
    )
    simulator = TCPSequenceSimulator(cfg)
    sizes = np.repeat(clean_sizes[:, None, :], args.ft_aug_variants, axis=1)
    times = np.repeat(clean_iat[:, None, :], args.ft_aug_variants, axis=1)
    for i in np.flatnonzero(protocols):
        for v in range(args.ft_aug_variants):
            seq = simulator.augment_tcp_sequence(raw[i], tcp_header_bytes=headers[i])
            sizes[i, v], times[i, v] = native_sequence_from_raw(
                seq, size_key, seq_len=seq_len
            )
    return sizes, times
