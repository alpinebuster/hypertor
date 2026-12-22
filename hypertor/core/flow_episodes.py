"""Few-shot episode sampling that keeps original Flow identities disjoint.

TCP augmentation creates multiple views of one captured Flow.  Those views are
not independent examples: an episode must choose distinct source Flow IDs for
Support and Query, then choose at most one view of each source Flow.
"""

from __future__ import annotations

import numpy as np
import torch


def _class_count(value, label):
    if isinstance(value, dict):
        if label in value:
            return int(value[label])
        if str(label) in value:
            return int(value[str(label)])
        raise KeyError(f"No episode count configured for class {label}")
    return int(value)


def sample_disjoint_flow_episode(
    data: dict[int, np.ndarray],
    labels: list[int],
    n_way: int,
    k_shot: int,
    q_query: int,
    group_ids: dict[int, np.ndarray] | None = None,
):
    """Return ``xs, ys, xq, yq`` with no source-Flow overlap.

    ``data[label]`` has shape ``[rows, C, H, W]``. ``group_ids[label]`` has
    one stable source-Flow ID per row; original and augmented variants share
    the same ID. If group IDs are omitted, every row is treated as independent.
    The global NumPy RNG is used so callers can keep their existing seed protocol.
    """
    labels = [int(label) for label in labels]
    if not 1 <= n_way <= len(labels):
        raise ValueError(f"n_way={n_way} is invalid for {len(labels)} labels")
    if not isinstance(k_shot, dict) and int(k_shot) < 1:
        raise ValueError("k_shot must be positive")
    if not isinstance(q_query, dict) and int(q_query) < 1:
        raise ValueError("q_query must be positive")

    chosen_labels = np.random.choice(np.asarray(labels), size=n_way, replace=False)
    support_x, support_y, query_x, query_y = [], [], [], []

    for local_label, raw_label in enumerate(chosen_labels.tolist()):
        label = int(raw_label)
        samples = np.asarray(data[label])
        if samples.ndim != 4 or len(samples) == 0:
            raise ValueError(f"class {label}: expected nonempty [N,C,H,W] data")

        if group_ids is None or label not in group_ids:
            groups = np.arange(len(samples), dtype=np.int64).astype(str)
        else:
            groups = np.asarray(group_ids[label]).astype(str)
        if groups.ndim != 1 or len(groups) != len(samples):
            raise ValueError(
                f"class {label}: source Flow IDs ({len(groups)}) do not match "
                f"sample rows ({len(samples)})"
            )
        if np.any(groups == ""):
            raise ValueError(f"class {label}: empty source Flow ID")

        unique_groups = np.unique(groups)
        k_class = _class_count(k_shot, label)
        q_class = _class_count(q_query, label)
        if k_class < 1 or q_class < 1:
            raise ValueError(f"class {label}: Support and Query counts must be positive")
        required = k_class + q_class
        if len(unique_groups) < required:
            raise ValueError(
                f"class {label}: only {len(unique_groups)} independent source Flows, "
                f"but its disjoint {k_class}-shot/{q_class}-query episode requires "
                f"{required}. Increase --samples-per-label or lower "
                "--train-fraction; Support/Query overlap is disabled."
            )

        selected_groups = np.random.choice(unique_groups, size=required, replace=False)
        selected_rows = []
        for group in selected_groups:
            candidates = np.flatnonzero(groups == group)
            # A source Flow may have one or more cached views. Select exactly
            # one row per source, so the number of variants never changes that
            # Flow's probability of entering Support or Query.
            clean_row = int(candidates[0])
            augmented_rows = candidates[1:]
            if len(augmented_rows) and np.random.random() < 0.5:
                selected_rows.append(int(np.random.choice(augmented_rows)))
            else:
                selected_rows.append(clean_row)

        support_rows = selected_rows[:k_class]
        query_rows = selected_rows[k_class:]
        support_x.append(samples[support_rows])
        query_x.append(samples[query_rows])
        support_y.extend([local_label] * k_class)
        query_y.extend([local_label] * q_class)

    xs = np.concatenate(support_x, axis=0)
    xq = np.concatenate(query_x, axis=0)
    ys = np.asarray(support_y, dtype=np.int64)
    yq = np.asarray(query_y, dtype=np.int64)

    support_order = np.random.permutation(len(ys))
    query_order = np.random.permutation(len(yq))
    xs, ys = xs[support_order], ys[support_order]
    xq, yq = xq[query_order], yq[query_order]

    return (
        torch.from_numpy(np.ascontiguousarray(xs)).float(),
        torch.from_numpy(np.ascontiguousarray(ys)).long(),
        torch.from_numpy(np.ascontiguousarray(xq)).float(),
        torch.from_numpy(np.ascontiguousarray(yq)).long(),
    )
