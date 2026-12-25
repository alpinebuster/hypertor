"""Packet-time utilities: raw cumulative microseconds, then derived IAT.

The raw cache stays in capture-record order. A derived sequence uses stable
chronological order if timestamps regress; never overwrite a timestamp with a
running maximum. All packet columns (and optional TCP headers) move together.
"""
from __future__ import annotations

import numpy as np


def chronological_sequence(sequence, tcp_header_bytes=None):
    """Return real packets in timestamp order, rebased to the first arrival.

    Preserve zero padding at the end, and preserve original order for equal
    timestamps. The input and optional header metadata are never modified.
    """
    raw = np.asarray(sequence, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 3 or not np.isfinite(raw).all():
        raise ValueError("Expected finite [features, packets] raw sequence")
    present = np.flatnonzero(raw[0] != 0)
    ordered = present[np.argsort(raw[2, present], kind="stable")]
    result = np.zeros_like(raw)
    n = len(ordered)
    result[:, :n] = raw[:, ordered]
    if n:
        result[2, :n] -= result[2, 0]
    headers = None
    if tcp_header_bytes is not None:
        source = np.asarray(tcp_header_bytes)
        if source.shape != (raw.shape[1],):
            raise ValueError("TCP header metadata must align with packets")
        headers = np.zeros_like(source)
        headers[:n] = source[ordered]
    return result, headers


def packet_iat_us(elapsed):
    """Difference actual chronological timestamps once, in float64.

    The first packet has no preceding arrival (IAT=0). A regression here is a
    programming error, not a reason to silently invent a different clock.
    """
    elapsed = np.asarray(elapsed, dtype=np.float64)
    if elapsed.ndim != 1 or not np.isfinite(elapsed).all():
        raise ValueError("Expected finite one-dimensional packet timestamps")
    if not elapsed.size:
        return elapsed.copy()
    iat = np.diff(elapsed, prepend=elapsed[0])
    if np.any(iat < 0):
        raise ValueError("Packet timestamps must be in chronological order")
    return iat
