"""Shared deterministic split and metadata helpers for non-few-shot baselines."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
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


@dataclass(frozen=True)
class ValidationSchedule:
    """Validation/early-stop cadence in primary optimizer updates.

    LEXNet samples random batches, not complete epochs. Automatic cadence
    therefore uses nominal passes (number of main-batch draws / pool size).
    Head-only updates after a push are deliberately excluded from this clock.
    Extra push evaluations do not consume patience faster.
    """
    interval: int
    patience_steps: int
    phase_end: int
    push_every: int
    max_steps: int
    automatic: bool
    train_count: int
    batch_count: int

    @classmethod
    def build(cls, *, train_count, batch_size, val_every, val_passes,
              patience, warm_steps, growth_until, grow_source, push_every,
              max_steps, min_patience_steps=0):
        if (train_count < 1 or batch_size < 1 or max_steps < 1 or
                val_every < 0 or patience < 0 or min_patience_steps < 0 or push_every < 0 or
                warm_steps < 0 or growth_until < 0 or
                not math.isfinite(val_passes) or val_passes <= 0):
            raise ValueError("Invalid validation schedule")
        batch_count = min(train_count, batch_size)
        automatic = val_every == 0
        interval = (max(1, math.ceil(val_passes * train_count / batch_count))
                    if automatic else val_every)
        # Allow multiple prototype push intervals and finish warm/growth phases.
        # Retain the best validation checkpoint from any phase, but require a
        # full patience horizon after the final scheduled growth/warm step.
        last_growth = (min(growth_until, max_steps) // push_every * push_every
                       if grow_source and push_every else 0)
        phase_end = min(max_steps, max(warm_steps, last_growth))
        horizon = max(patience * interval, 2 * push_every, min_patience_steps) if patience else 0
        return cls(interval, horizon, phase_end, push_every, max_steps,
                   automatic, train_count, batch_count)

    def nominal_passes(self, step):
        return step * self.batch_count / self.train_count

    def due(self, step):
        return (step == 1 or step == self.max_steps or step % self.interval == 0
                or (self.automatic and self.push_every > 0 and
                    step % self.push_every == 0))

    def should_stop(self, step, best_step):
        return (self.patience_steps > 0 and best_step > 0 and
                step >= max(self.phase_end, best_step) + self.patience_steps)
