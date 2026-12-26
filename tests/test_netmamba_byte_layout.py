from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUPERVISED_DIR = ROOT / "data" / "exps" / "supervised"
if str(SUPERVISED_DIR) not in sys.path:
    sys.path.insert(0, str(SUPERVISED_DIR))

SPEC = importlib.util.spec_from_file_location(
    "prepare_netmambaplus_supervised_byte_layout",
    SUPERVISED_DIR / "prepare_netmambaplus_supervised.py",
)
assert SPEC is not None and SPEC.loader is not None
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)


def test_netmambaplus_bidirectional_bytes_use_upstream_10x160_layout():
    assert PREP.BYTE_PACKET_NUM == 10
    assert PREP.HEADER_BYTES == 80
    assert PREP.PAYLOAD_BYTES == 80
    assert PREP.BYTES_PER_PACKET == 160
    assert PREP.BYTE_LEN == 1600

    source = np.arange(PREP.BYTE_LEN, dtype=np.uint8)
    row = PREP.make_json_row(
        source,
        np.zeros(20, dtype=np.float32),
        np.full(20, 0.5, dtype=np.float32),
        0,
        "Browsing",
        "signed_sizes",
        1500,
    )

    assert len(row["data"]) == PREP.BYTE_PACKET_NUM
    assert all(len(packet.split()) == PREP.BYTES_PER_PACKET for packet in row["data"])
    restored = np.asarray(
        [int(value) for packet in row["data"] for value in packet.split()],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(restored, source)
