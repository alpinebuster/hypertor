"""Shared deterministic split and metadata helpers for non-few-shot baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


def parse_label_spec(spec: str | None, available: Iterable[int]) -> list[int]:
    available_set = {int(x) for x in available}
    if not spec:
        labels = sorted(available_set)
    else:
        labels = []
        for token in spec.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                lo, hi = (int(x) for x in token.split("-", 1))
                if hi < lo:
                    raise ValueError(f"Invalid label range: {token}")
                labels.extend(range(lo, hi + 1))
            else:
                labels.append(int(token))
        labels = sorted(set(labels))
    if len(labels) < 2:
        raise ValueError(f"Need at least two classes; got {labels}")
    missing = sorted(set(labels) - available_set)
    if missing:
        raise ValueError(
            f"Requested labels are not present: {missing}; available={sorted(available_set)}"
        )
    return labels


def train_valid_indices(
    count: int,
    label: int,
    split_seed: int,
    val_share_of_train: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a class's outer-Train rows into Train and Validation.

    `val_share_of_train` is relative to the outer Train pool. With outer
    train_fraction=0.8 and total val_fraction=0.1, pass 0.125 to obtain an
    approximately 70/10/20 Train/Validation/Test split.
    """
    count = int(count)
    if count < 2:
        raise ValueError(
            f"class {label} has only {count} outer-Train flows; at least two "
            "are required to make disjoint Train and Validation subsets"
        )
    if not 0.0 < val_share_of_train < 1.0:
        raise ValueError("val_share_of_train must be strictly between 0 and 1")
    n_val = int(round(count * val_share_of_train))
    n_val = min(max(n_val, 1), count - 1)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(split_seed), int(label), 0x5A17])
    )
    order = rng.permutation(count)
    val_idx = np.sort(order[:n_val])
    train_idx = np.sort(order[n_val:])
    if np.intersect1d(train_idx, val_idx).size:
        raise RuntimeError(f"class {label}: Train/Validation overlap")
    return train_idx, val_idx


def atomic_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def safe_class_name(name: str) -> str:
    out = []
    for ch in str(name):
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        elif ch.isspace():
            out.append("_")
    value = "".join(out).strip("_")
    return value or "class"
