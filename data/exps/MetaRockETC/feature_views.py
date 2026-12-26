"""Build the native MeTaRockETC packet-size/time series from raw packet records.

The shared PCAP cache is only a raw packet store.  This module deliberately does
not import HyperTor's normalized feature view or its normalization constants.
"""

from __future__ import annotations

import numpy as np


METAROCKETC_INPUT_FEATURE_NAMES = (
    "signed_packet_size_sequence",
    "packet_inter_arrival_time_sequence_seconds",
)

# Raw-flow cache field positions: direction, IP packet length, relative timestamp.
# These are raw packet metadata fields, not HyperTor model features.
RAW_DIRECTION_INDEX = 0
RAW_PACKET_LENGTH_INDEX = 1
RAW_TIMESTAMP_INDEX = 2
RAW_TIMESTAMP_SCALE = 1_000_000.0  # raw packet timestamps are stored in microseconds


def metarocketc_feature_view(
    raw_sequence: np.ndarray,
    seq_len: int,
    *,
    direction_index: int = RAW_DIRECTION_INDEX,
    packet_length_index: int = RAW_PACKET_LENGTH_INDEX,
    timestamp_index: int = RAW_TIMESTAMP_INDEX,
) -> np.ndarray:
    """Convert one raw flow ``[features, packets]`` into ``[2, seq_len]``.

    Channel 0 is the signed packet length (direction * IP packet length).
    Channel 1 is the inter-arrival time in seconds.  Packets are stably sorted
    by their capture timestamp, the first IAT is zero, and the result is
    zero-padded or truncated exactly like the original fixed-length TS input.

    No HyperTor normalized model features are read or inverted here.
    """
    if isinstance(seq_len, bool) or int(seq_len) != seq_len or int(seq_len) < 1:
        raise ValueError("seq_len must be a positive integer")
    seq_len = int(seq_len)

    values = np.asarray(raw_sequence, dtype=np.float64)
    indices = (int(direction_index), int(packet_length_index), int(timestamp_index))
    if values.ndim != 2 or min(indices) < 0 or max(indices) >= values.shape[0]:
        raise ValueError(
            "raw_sequence must be [features, packets] and contain direction, "
            f"packet length and timestamp rows; got {values.shape}"
        )
    if not np.isfinite(values[list(indices)]).all():
        raise ValueError("raw packet metadata contains non-finite values")

    direction = values[indices[0]]
    packet_length = values[indices[1]]
    timestamp_us = values[indices[2]]

    # Direction zero is the raw-cache padding marker.  Keep the packet columns
    # aligned while sorting; stable order makes equal timestamps deterministic.
    present = np.flatnonzero(direction != 0)
    output = np.zeros((2, seq_len), dtype=np.float32)
    if not present.size:
        return output

    order = present[np.argsort(timestamp_us[present], kind="stable")]
    n = min(seq_len, len(order))
    order = order[:n]

    selected_direction = direction[order]
    selected_length = packet_length[order]
    selected_time = timestamp_us[order]
    elapsed_us = selected_time - selected_time[0]
    iat_us = np.diff(elapsed_us, prepend=elapsed_us[0])
    if np.any(iat_us < 0):
        raise ValueError("packet timestamps must be chronological after sorting")
    if np.any(selected_length < 0):
        raise ValueError("packet lengths must be nonnegative")

    output[0, :n] = selected_direction * selected_length
    output[1, :n] = iat_us / RAW_TIMESTAMP_SCALE
    if not np.isfinite(output).all():
        raise ValueError("MeTaRockETC feature conversion produced non-finite values")
    return output
