"""MeTaRockETC's native two-channel packet-size/time feature view."""

from __future__ import annotations

import numpy as np

from hypertor.core import pcap_cache as pc


METAROCKETC_INPUT_FEATURE_NAMES = (
    "signed_packet_size_sequence",
    "packet_inter_arrival_time_sequence_seconds",
)
METAROCKETC_SOURCE_FEATURE_NAMES = (
    "pkt_dir_seq",
    "pkt_len_seq",
    "pkt_usec_seq",
)


def metarocketc_feature_view(normalized_arrays: np.ndarray) -> np.ndarray:
    """Convert HyperTor's normalized raw view to MeTaRockETC's native 2-channel TS.

    The original MeTaRockETC preprocessing consumes packet-size and time series.
    Here packet sizes are signed by direction, and elapsed microseconds are
    converted to per-packet inter-arrival seconds. The inverse scales mirror
    ``pcap_cache._normalize_features``; zero-padded packets remain zero.

    Input:  [N, 1, 15, T] normalized raw-flow arrays.
    Output: [N, 1,  2, T] signed-size/IAT arrays.
    """
    values = np.asarray(normalized_arrays, dtype=np.float32)
    if (
        values.ndim != 4
        or values.shape[1] != 1
        or values.shape[2] != pc.LEN_FEATURES
    ):
        raise ValueError(
            "MeTaRockETC expects normalized flow arrays shaped [N,1,15,T], "
            f"got {values.shape}"
        )

    selected = pc.select_feature_axis(
        values, METAROCKETC_SOURCE_FEATURE_NAMES, axis=2
    ).astype(np.float64, copy=False)
    direction = selected[:, :, 0, :]
    packet_length = np.rint(
        selected[:, :, 1, :] * pc.NORMALIZATION["packet_length_bytes"]
    )
    elapsed_us = np.expm1(
        selected[:, :, 2, :] * np.log1p(pc.NORMALIZATION["elapsed_time_us"])
    )
    elapsed_us = np.maximum.accumulate(np.maximum(elapsed_us, 0.0), axis=-1)
    iat_seconds = np.diff(
        elapsed_us, axis=-1, prepend=elapsed_us[..., :1]
    ) / 1_000_000.0
    signed_packet_size = direction * packet_length

    output = np.stack((signed_packet_size, iat_seconds), axis=2).astype(
        np.float32, copy=False
    )
    if not np.isfinite(output).all():
        raise ValueError("MeTaRockETC feature conversion produced non-finite values")
    return output
