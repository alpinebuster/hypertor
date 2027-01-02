"""Native LEXNet input, supervised source training, episodic support-only FT.
HyperTor main raw-cache private API is used deliberately.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
import logging
import math
import random
import sys
import time
import tempfile
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import kurtosis

from utils.model_loading import load_model

from hypertor.core.metrics import class_balanced_accuracy
from hypertor.core.episode_capacity import (
    apply_adaptive_query,
    count_for_class,
    rebalance_split_counts,
    required_test_flows,
    query_metadata,
)
from hypertor.core.baseline_validation import validation_indices
from hypertor.aug.tcp import tor
from hypertor.core import pcap_cache as pc
from hypertor.core.run_directories import resolve_output_dir
from hypertor.core.experiment_artifacts import (
    finish_experiment,
    start_experiment,
    update_experiment_data,
)
from hypertor.core.experiment_logging import log_dataset_splits, log_result
from hypertor.aug.tcp.tor import TCPAugmentationConfig, TCPSequenceSimulator


MIN_SEQLEN = 16
MAX_SEQLEN = 1024
T = 20
C = 32
SOURCE_SCHEDULE_VERSION = "lexnet-official-epoch-schedule-v1"
LEXNET_SOURCE_FEATURES = ("pkt_dir_seq", "pkt_len_seq")
COEFS = dict(crs_ent=1.0, clst=0.8, sep=-0.08, reg_protos=1e-3, reg_last=1e-4)
BATCH_LOG_EVERY = 1
_BATCH_LOG_COUNT = 0
_BATCH_LOG_CONTEXT = "LEXNet"


def configure_batch_logging(every=1):
    """Log compact input/output diagnostics every N train/eval batches; 0 disables."""
    global BATCH_LOG_EVERY, _BATCH_LOG_COUNT
    value = int(every)
    if value < 0:
        raise ValueError("batch_log_every must be nonnegative (0 disables batch logs)")
    BATCH_LOG_EVERY = value
    _BATCH_LOG_COUNT = 0


def _tensor_summary(value):
    value = torch.as_tensor(value).detach()
    flat = value.reshape(-1)
    finite = flat[torch.isfinite(flat)] if flat.is_floating_point() else flat
    if finite.numel():
        stats = {
            "min": float(finite.min().cpu()),
            "max": float(finite.max().cpu()),
            "mean": float(finite.float().mean().cpu()),
            "std": float(finite.float().std(unbiased=False).cpu()),
        }
    else:
        stats = {"min": None, "max": None, "mean": None, "std": None}
    stats.update(
        shape=list(value.shape),
        dtype=str(value.dtype),
        device=str(value.device),
        nonfinite=int(flat.numel() - finite.numel()),
        head=[float(v) for v in flat[:8].float().cpu().tolist()],
    )
    return stats


def log_batch_io(context, x, y, logits, loss=None, distances=None):
    """Print compact per-batch input, target and model-output diagnostics."""
    global _BATCH_LOG_COUNT
    _BATCH_LOG_COUNT += 1
    if BATCH_LOG_EVERY <= 0 or (_BATCH_LOG_COUNT - 1) % BATCH_LOG_EVERY:
        return

    target = torch.as_tensor(y).detach().reshape(-1).long().cpu()
    prediction = torch.as_tensor(logits).detach().argmax(dim=1).reshape(-1).cpu()
    labels, counts = torch.unique(target, return_counts=True)
    predicted, predicted_counts = torch.unique(prediction, return_counts=True)
    output = {
        "logits": _tensor_summary(logits),
        "label_hist": {
            str(int(k)): int(v) for k, v in zip(labels.tolist(), counts.tolist())
        },
        "pred_hist": {
            str(int(k)): int(v)
            for k, v in zip(predicted.tolist(), predicted_counts.tolist())
        },
        "accuracy_pct": (
            float((prediction == target).float().mean()) * 100.0
            if len(target)
            else None
        ),
    }
    if loss is not None:
        output["loss"] = float(torch.as_tensor(loss).detach().cpu())
    if distances is not None:
        output["prototype_distances"] = _tensor_summary(distances)
    record = {"context": context, "input": _tensor_summary(x), "output": output}
    print("[LEXNet batch] " + json.dumps(record, sort_keys=True), flush=True)


def configure_sequence_length(seqlen):
    """Set the LEXNet temporal input dimension (16..1024 packets)."""
    global T
    value = int(seqlen)
    if not MIN_SEQLEN <= value <= MAX_SEQLEN:
        raise ValueError(
            f"--seqlen must be between {MIN_SEQLEN} and {MAX_SEQLEN} packets"
        )
    T = value
    return T


def parse_labels(spec, data):
    if not spec:
        labels = sorted(data)
    else:
        labels = []
        for item in spec.split(","):
            if "-" in item:
                lo, hi = map(int, item.split("-"))
                labels.extend(range(lo, hi + 1))
            else:
                labels.append(int(item))
        labels = sorted(set(labels))

    if not 2 <= len(labels) <= 8 or set(labels) - set(data):
        raise ValueError(f"Invalid selected labels {labels}; available {sorted(data)}")

    return labels


def signed_sizes(raw, seqlen=None):
    """Build LEXNet's native signed-size sequence from direction and length."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("Invalid packet sequence")
    selected = pc.select_feature_axis(raw, LEXNET_SOURCE_FEATURES, axis=0)
    target = T if seqlen is None else int(seqlen)
    if not MIN_SEQLEN <= target <= MAX_SEQLEN:
        raise ValueError(f"seqlen must be between {MIN_SEQLEN} and {MAX_SEQLEN}")

    z = np.zeros(target, dtype=np.float32)
    n = min(target, selected.shape[1])
    # The upstream LEXNet loader consumes the original signed packet sizes:
    # abs(size) and sign(size) are scaled independently later. Do not clip
    # lengths here; the original implementation has no MTU/GRO truncation.
    z[:n] = selected[0, :n] * selected[1, :n]

    return z


def _flow_split_indices(count, label, train_fraction, seed, min_test_flows=0):
    """Deterministic split with the minimum required Test capacity."""
    if count < 2:
        raise ValueError(f"class {label} needs at least two flows for train/test split")
    n_train, n_test, _ = rebalance_split_counts(
        count, train_fraction, min_test_flows, label=label
    )
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(label)]))
    order = rng.permutation(count)
    return np.sort(order[:n_train]), np.sort(order[n_train : n_train + n_test])


def load_pool(args, augment):
    """Load one labeled PCAP pool through HyperTor's raw-flow cache.

    Train/test partitioning happens later on these extracted original flows.
    """
    root = Path(args.data_pcap_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    options = pc.PcapOptions(
        recursive=args.recursive,
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        active_timeout=getattr(args, "active_timeout", 3600),
        label_map=args.label_map,
        strict_labels=True,
        deduplicate=args.deduplicate,
        sampling_seed=args.data_seed,
        include_udp=args.include_udp,
        parser_backend="darkflow",
    )
    cache = Path(args.cache_dir).expanduser().resolve() / "pcap" / args.dataset
    records = pc._inventory(root, options)
    with pc._build_lock(cache / ".build.lock"):
        unique, _ = pc._deduplicate(root, records, cache, options.deduplicate)
        raw_sources, skipped_pcaps = pc._collect_raw_sources(
            root, unique, cache, options
        )
        pc._log_raw_flow_inventory(raw_sources, options)
        selected, _ = pc._select_flows(
            raw_sources, args.samples_per_label, args.drop_seq_len, args.data_seed
        )
    if not selected:
        raise ValueError(f"No eligible flows in {root}")

    # Cache raw-derived signed arrays, not HyperTor's normalized tensors
    # Only selected original flows contribute labels. Each augmented view has the same origin
    cfg = TCPAugmentationConfig(
        simulate_nagle=augment and args.nagle,
        simulate_packet_shift=augment and args.shift,
        simulate_packet_loss=augment and args.loss,
        simulate_packet_duplication=False,
        target_seq_len=T,
        drop_seq_len=args.drop_seq_len,
        seed=None,
    )
    min_test_flows = 1 if getattr(args, "supervised", False) else required_test_flows(
        args.k_shot,
        args.q_query,
        adaptive_k=getattr(args, "adaptive_query", False),
    )
    key = pc._digest(
        [
            str(root),
            records,
            skipped_pcaps,
            pc.RAW_CACHE_VERSION,
            pc._file_sha256(Path(tor.__file__)),
            pc._file_sha256(Path(__file__)),
            dataclasses.asdict(options),
            dataclasses.asdict(cfg),
            args.samples_per_label,
            args.train_fraction,
            args.split_seed,
            min_test_flows,
            args.aug_variants,
            args.aug_seed,
        ]
    )
    out = Path(args.cache_dir) / "lexnet" / args.dataset / (key + ".npz")
    pc.log_pcap_view_hash(key, args.dataset, "lexnet/flow-pool", out)
    if out.is_file():
        with np.load(out, allow_pickle=False) as f:
            return {
                int(k[2:]): (f[k], f["a_" + k[2:]])
                for k in f.files
                if k.startswith("b_")
            }

    sim = TCPSequenceSimulator(cfg) if augment else None
    data = {}
    for label, refs in selected.items():
        base, views = [], []
        train_idx, _ = _flow_split_indices(
            len(refs), label, args.train_fraction, args.split_seed, min_test_flows
        )
        train_flow_indices = set(train_idx.tolist())
        for flow_index, (db, identity, _) in enumerate(refs):
            raw, protocol = pc._load_sequence_and_protocol(db, identity)
            base_row = signed_sizes(raw)
            base.append(base_row)
            v = []
            if sim is not None:
                if flow_index in train_flow_indices and int(protocol) == 6:
                    # Augmentation is generated only for original Train TCP flows.
                    for j in range(args.aug_variants):
                        seed = int(
                            pc._digest(
                                [args.aug_seed + j, str(db.resolve()), identity]
                            )[:8],
                            16,
                        )
                        with pc._isolated_seed(seed):
                            augmented = sim.augment_tcp_sequence(
                                raw.copy(),
                                **({"tcp_header_bytes": pc._load_tcp_headers(db, identity)}
                                   if cfg.simulate_nagle else {}),
                            )

                        if augmented.shape != (pc.LEN_FEATURES, T):
                            raise ValueError(
                                f"Unexpected augmentation shape: {augmented.shape}"
                            )
                        v.append(signed_sizes(augmented))
                elif int(protocol) in (0, 6, 17):
                    # Fixed-shape clean placeholders. Test placeholders are discarded
                    # by split_pool; UDP/mixed flows never enter the TCP simulator.
                    v = [base_row.copy() for _ in range(args.aug_variants)]
                else:
                    raise ValueError(f"Unsupported transport protocol {protocol}")

            views.append(v)

        b = np.stack(base)
        a = np.asarray(views, dtype=np.float32).reshape(
            len(b), args.aug_variants if augment else 0, T
        )
        data[label] = b, a
        print(f"pool: class={label} base={len(b)} views/flow={a.shape[1]}", flush=True)

    if pc._inventory(root, options) != records:
        raise RuntimeError("PCAP inventory changed during extraction")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=out.parent, suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(
            name,
            **{
                f"{p}_{k}": v[i]
                for k, v in data.items()
                for i, p in enumerate(("b", "a"))
            },
        )
        os.replace(name, out)
    finally:
        Path(name).unlink(missing_ok=True)

    return data


def split_pool(data, train_fraction, seed, min_test_flows=0):
    """Split original flows; retain views for Train and make Test view-free."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1")

    train, test, summary = {}, {}, {}
    for label, (base, views) in sorted(data.items()):
        if len(base) != len(views):
            raise ValueError(f"class {label}: base/view count mismatch")
        if len(base) < 2:
            raise ValueError(
                f"class {label} needs at least two extracted flows for train/test split"
            )

        train_idx, test_idx = _flow_split_indices(
            len(base), label, train_fraction, seed, min_test_flows
        )

        # Explicitly guard against accidental overlap if this logic is changed
        if np.intersect1d(train_idx, test_idx).size:
            raise RuntimeError(f"class {label}: train/test flow overlap")

        train[label] = (base[train_idx], views[train_idx])
        # Strict clean Test: no augmented view is retained for Support or Query.
        test[label] = (
            base[test_idx],
            np.empty((len(test_idx), 0, T), dtype=np.float32),
        )
        requested_train = min(max(int(len(base) * train_fraction), 1), len(base) - 1)
        requested_test = len(base) - requested_train
        summary[str(label)] = {
            "total_flows": int(len(base)),
            "requested_train_flows": int(requested_train),
            "requested_test_flows": int(requested_test),
            "train_flows": int(len(train_idx)),
            "test_flows": int(len(test_idx)),
            "moved_train_to_test": int(len(test_idx) - requested_test),
            "minimum_test_flows": int(min_test_flows),
        }
        print(
            f"split: class={label} total={len(base)} "
            f"train={len(train_idx)} test={len(test_idx)}",
            flush=True,
        )

    return train, test, summary


def fit_scalers(data, labels):
    x = np.concatenate([data[k][0] for k in labels])
    return MinMaxScaler().fit(np.abs(x)), MinMaxScaler().fit(np.sign(x))


def transform(x, scalers):
    # Equivalent to original np.concatenate + reshape(order='F'); no clipping.
    x = np.asarray(x, np.float32)
    size, direction = scalers
    return np.stack(
        [size.transform(np.abs(x)), direction.transform(np.sign(x))], axis=-1
    )[:, None].astype(np.float32)


def normalized_pool(data, scalers):
    result = {}
    for k, (b, a) in data.items():
        b = (
            transform(b, scalers)
            if len(b)
            else np.empty((0, 1, T, 2), dtype=np.float32)
        )
        a = (
            transform(a.reshape(-1, T), scalers).reshape(len(b), a.shape[1], 1, T, 2)
            if a.shape[1] and len(b)
            else np.empty((len(b), a.shape[1], 1, T, 2), np.float32)
        )
        result[k] = b, a
    return result


def draw_views(b, a, probability, rng):
    x = b.copy()
    if a.shape[1] and probability:
        mask = rng.random(len(b)) < probability
        idx = np.flatnonzero(mask)
        if len(idx):
            x[idx] = a[idx, rng.integers(a.shape[1], size=len(idx))]
    return x


def episode(data, labels, n, k, q, rng):
    chosen = rng.choice(labels, n, replace=False).tolist()
    sb, sa, sy, qb, qy = [], [], [], [], []
    for j, label in enumerate(chosen):
        b, a = data[label]
        k_class = count_for_class(k, label)
        q_class = count_for_class(q, label)
        required = k_class + q_class
        if len(b) < required:
            raise ValueError(
                f"class {label}: only {len(b)} independent source Flows, but a "
                f"disjoint {k_class}-shot/{q_class}-query episode requires "
                f"{required}. Increase --samples-per-label or adjust "
                "--train-fraction; Support/Query overlap is disabled."
            )
            
        # Support and Query are selected from distinct original Flow IDs.
        selected = rng.choice(len(b), required, replace=False)
        s, t = selected[:k_class], selected[k_class:]
        sb.append(b[s])
        sa.append(a[s])
        sy.extend([j] * k_class)
        qb.append(b[t])
        qy.extend([j] * q_class)

    s = rng.permutation(sum(len(x) for x in sb))
    t = rng.permutation(sum(len(x) for x in qb))

    return (
        np.concatenate(sb)[s],
        np.concatenate(sa)[s],
        np.asarray(sy)[s],
        np.concatenate(qb)[t],
        np.asarray(qy)[t],
        chosen,
    )


def build_model(n, owners, device):
    identity = F.one_hot(torch.tensor(owners), n).float()  # upstream keeps on CPU
    mapping = {i: [j for j, k in enumerate(owners) if k == i] for i in range(n)}
    configuration = dict(
        model_name="lexnet",
        base_architecture="lexnet_backbone",
        baseline_activation_function="sigmoid",
        prototype_activation_function="log",
    )

    return load_model(
        configuration, (len(owners), C, 1, 1), identity, mapping, [T, 2], n
    ).to(device)


def proto_owners(model):
    return model.prototype_class_identity.argmax(1).tolist()


def loss_fn(model, x, y, outputs=None):
    logits, distances = model(x) if outputs is None else outputs
    mask = model.prototype_class_identity.to(y.device)[..., y].T
    max_dist = math.prod(model.prototype_shape[1:])
    # Official objective including masks and L2 norm regularizers.
    cluster = (max_dist - ((max_dist - distances) * mask).max(1).values).mean()
    separation = (max_dist - ((max_dist - distances) * (1 - mask)).max(1).values).mean()
    regp = model.prototype_vectors.norm(p=2)
    reglast = (
        model.last_layer.weight * (1 - model.prototype_class_identity.T.to(y.device))
    ).norm(p=2)

    return (
        COEFS["crs_ent"] * F.cross_entropy(logits, y)
        + COEFS["clst"] * cluster
        + COEFS["sep"] * separation
        + COEFS["reg_protos"] * regp
        + COEFS["reg_last"] * reglast
    )


def optimizer(model, feature_lr, proto_lr, head_lr):
    """Episode-time optimizer used only for target Support adaptation."""
    return torch.optim.Adam(
        [
            {
                "params": model.features.parameters(),
                "lr": feature_lr,
                "weight_decay": 1e-3,
            },
            {"params": [model.prototype_vectors], "lr": proto_lr},
            {"params": model.last_layer.parameters(), "lr": head_lr},
        ]
    )


def source_optimizers(model, args):
    """The three independent optimizers used by the upstream LEXNet schedule."""
    warm_optimizer = torch.optim.Adam(
        [{"params": [model.prototype_vectors], "lr": args.source_proto_lr}]
    )
    joint_optimizer = torch.optim.Adam(
        [
            {
                "params": model.features.parameters(),
                "lr": args.source_lr,
                "weight_decay": 1e-3,
            },
            {"params": [model.prototype_vectors], "lr": args.source_proto_lr},
        ]
    )
    head_optimizer = torch.optim.Adam(
        [{"params": model.last_layer.parameters(), "lr": args.source_head_lr}]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        joint_optimizer,
        step_size=args.joint_lr_step_size,
        gamma=args.gamma_lr,
    )
    return warm_optimizer, joint_optimizer, head_optimizer, scheduler



def is_source_push_epoch(epoch, args):
    """Match upstream push_epochs = range(epochs)[::push_freq] (1-based loop)."""
    return (
        epoch >= args.source_push_start
        and epoch < args.source_epochs
        and epoch % args.source_push_freq == 0
    )

def source_epoch(
    model, opt, base, augmented, labels, args, device, rng, *, epoch=None, phase="source"
):
    """One complete shuffled pass over original source Flows."""
    global _BATCH_LOG_CONTEXT
    order = rng.permutation(len(labels))
    losses = []
    total_batches = math.ceil(len(order) / args.source_batch_size)
    for batch_index, start in enumerate(range(0, len(order), args.source_batch_size), 1):
        ids = order[start : start + args.source_batch_size]
        x = draw_views(base[ids], augmented[ids], args.aug_probability, rng)
        previous_context = _BATCH_LOG_CONTEXT
        _BATCH_LOG_CONTEXT = (
            f"source epoch={epoch if epoch is not None else '?'} phase={phase} "
            f"batch={batch_index}/{total_batches}"
        )
        try:
            losses.append(update(model, opt, tensor(x, device), tensor(labels[ids], device)))
        finally:
            _BATCH_LOG_CONTEXT = previous_context
    if not losses:
        raise ValueError("LEXNet source epoch received no training Flows")
    return float(np.mean(losses))


def stage(model, mode):
    if mode not in {"warm", "joint", "head"}:
        raise ValueError(f"Unknown LEXNet training stage: {mode}")
    # Upstream train_or_test() calls model.train() in every train phase.
    # Frozen backbone parameters do not imply frozen BatchNorm statistics.
    model.train()
    for p in model.features.parameters():
        p.requires_grad_(mode == "joint")

    model.prototype_vectors.requires_grad_(mode != "head")
    model.last_layer.weight.requires_grad_(mode == "head")


def update(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    logits, distances = model(x)
    loss = loss_fn(model, x, y, outputs=(logits, distances))
    loss.backward()
    opt.step()
    log_batch_io(_BATCH_LOG_CONTEXT, x, y, logits, loss, distances)
    return float(loss.detach())


def classwise_min_distances_all_samples(distances, owners, n_classes):
    """Per-sample minimum distance to each class's prototypes.

    This is the vectorized equivalent of the upstream push.py
    `global_samples_dist` -> per-class minimum loop. Every sample contributes
    to every class column, irrespective of its ground-truth label.
    """
    columns = []
    for cls in range(n_classes):
        prototype_indices = [i for i, owner in enumerate(owners) if owner == cls]
        if not prototype_indices:
            raise ValueError(f"No LEXNet prototypes are assigned to class {cls}")
        columns.append(
            distances[:, prototype_indices].flatten(1).min(dim=1).values
        )
    return torch.stack(columns, dim=1)


def growth_candidates(class_mean_distances, owners, epoch_number=None, cap=None):
    """Return classes selected by the upstream LEXNet prototype-growth rule."""
    means = np.asarray(class_mean_distances, dtype=np.float64)
    if epoch_number is not None and int(epoch_number) >= 100:
        return []
    if means.ndim != 1 or not np.isfinite(means).all() or len(means) < 2:
        return []
    if np.ptp(means) <= 1e-12 or not kurtosis(means) > 0:
        return []
    percentile = 75 if epoch_number is None or int(epoch_number) < 60 else 90
    threshold = np.percentile(means, percentile)
    return [
        cls for cls in range(len(means))
        if means[cls] > threshold and (cap is None or owners.count(cls) < cap)
    ]


@torch.no_grad()
def push(model, x, y, device, batch_size, grow=False, cap=None, epoch_number=None):
    """Project 1x1 prototypes and apply the original LEXNet growth policy.

    `epoch_number` enables the upstream epoch gates: growth is disabled from
    epoch 100 onward; epochs <60 use the 75th percentile and epochs 60-99 use
    the 90th percentile. `cap=None` means no additional cap, matching upstream.
    The caller decides whether to rebuild/reinitialize after a growth event.
    """
    model.eval()

    owners = proto_owners(model)
    n = model.nbclass
    best = torch.full((len(owners),), float("inf"), device=device)
    patch = model.prototype_vectors.detach().clone()
    # The upstream growth statistic averages each class's prototype distance
    # over *all* Train samples, not only samples belonging to that class.
    # This mirrors global_samples_dist -> output_class in utils/push.py.
    track_growth = bool(
        grow and (epoch_number is None or int(epoch_number) < 100)
    )
    growth_sums = torch.zeros(n, device=device) if track_growth else None
    growth_count = 0
    class_prototypes = {
        cl: [j for j, owner in enumerate(owners) if owner == cl]
        for cl in range(n)
    }
    for i in range(0, len(x), batch_size):
        z = x[i : i + batch_size].to(device)
        yy = y[i : i + batch_size].to(device)
        f, d = model.push_forward(z)  # [B,C,20,2], [B,P,20,2]
        if track_growth:
            growth_sums += classwise_min_distances_all_samples(
                d, owners, n
            ).sum(dim=0)
            growth_count += len(yy)
        for cl in range(n):
            rows = torch.nonzero(yy == cl, as_tuple=True)[0]
            ps = class_prototypes[cl]
            if not len(rows):
                continue
            for j in ps:
                dist = d[rows, j].reshape(-1)
                v, idx = dist.min(0)
                if v < best[j]:
                    best[j] = v
                    spatial = d.shape[2] * d.shape[3]
                    r = rows[idx // spatial]
                    pos = idx % spatial
                    patch[j, :, 0, 0] = f[r, :, pos // d.shape[3], pos % d.shape[3]]

    if not bool(torch.isfinite(best).all()):
        raise ValueError("Push: class missing in training samples")

    model.prototype_vectors.copy_(patch)
    if not track_growth:
        return model, False

    means = (growth_sums / max(1, growth_count)).cpu().numpy()
    extra = growth_candidates(means, owners, epoch_number=epoch_number, cap=cap)
    if not extra:
        return model, False

    new = build_model(n, owners + extra, device)
    new.features.load_state_dict(model.features.state_dict())
    new.prototype_vectors[: len(owners)].copy_(model.prototype_vectors)
    new.last_layer.weight[:, : len(owners)].copy_(model.last_layer.weight)

    # The supervised caller mirrors upstream's rebuild-after-growth behavior
    # and only needs the enlarged owner map. Avoid a second push that would be
    # discarded when it reinitializes the model.
    if epoch_number is not None:
        return new, True

    # The legacy episodic adapter retains its historical in-place growth path.
    return push(new, x, y, device, batch_size, False, cap)[0], True


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    return (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    )


def count(model):
    # Stage flags may temporarily freeze learned tensors. Only upstream `ones` is permanently fixed
    return sum(p.numel() for name, p in model.named_parameters() if name != "ones")


def source_arrays(data, labels):
    b = np.concatenate([data[k][0] for k in labels])
    a = np.concatenate([data[k][1] for k in labels])
    y = np.concatenate(
        [np.full(len(data[k][0]), j, dtype=np.int64) for j, k in enumerate(labels)]
    )
    return b, a, y


def tensor(x, device="cpu"):
    return torch.as_tensor(x, device=device)


def source_snapshot(model, labels):
    return {
        "features": {
            k: v.detach().cpu().clone() for k, v in model.features.state_dict().items()
        },
        "prototype_vectors": model.prototype_vectors.detach().cpu().clone(),
        "last_layer": {
            k: v.detach().cpu().clone()
            for k, v in model.last_layer.state_dict().items()
        },
        "prototype_owners": [int(x) for x in proto_owners(model)],
        "source_labels": [int(x) for x in labels],
    }


def source_train(args, data, labels, device, val=None, val_labels=None, n_way=None):
    """Pretrain the LEXNet source model with the original epoch-based schedule.

    The source split remains Flow-disjoint and may use HyperTor TCP augmentation,
    but the optimizer phases, push cadence, LR schedule and head-only epochs
    follow the upstream LEXNet training procedure.
    """
    n = len(labels)
    if val is not None and (
        val_labels is None or n_way is None or n_way > len(val_labels)
    ):
        raise ValueError("Validation N-way must not exceed the source validation classes")

    rng = np.random.default_rng(args.seed + 17)
    b, a, y = source_arrays(data, labels)
    sync(device)
    reset_peak(device)
    start = time.perf_counter()
    model = build_model(
        n, [i for i in range(n) for _ in range(args.prototypes)], device
    )
    warm_opt, joint_opt, head_opt, scheduler = source_optimizers(model, args)

    head_epochs = 0
    source_peak = peak(device)
    best_state, best_score, best_epoch, bad, history = None, -float("inf"), None, 0, []
    segment_epoch = 0
    completed_epochs = 0

    def validate(epoch, phase):
        nonlocal best_state, best_score, best_epoch, bad, source_peak
        if val is None:
            return False
        import copy

        opts = copy.copy(args)
        opts.warmup, opts.eval_episodes, opts.eval_seed = (
            0,
            args.val_episodes,
            args.eval_seed + 1,
        )
        devices = (
            [
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            ]
            if device.type == "cuda"
            else []
        )
        if device.type == "cuda":
            source_peak = max(source_peak, peak(device))
        if getattr(args, "supervised", False):
            score = direct_metrics(model, val, val_labels, device, args.source_batch_size)["accuracy_pct"]
        else:
            candidate = source_snapshot(model, labels)
            candidate = dict(
                candidate,
                features={k: v.to(device) for k, v in candidate["features"].items()},
                prototype_vectors=candidate["prototype_vectors"].to(device),
                last_layer={k: v.to(device) for k, v in candidate["last_layer"].items()},
            )
            with torch.random.fork_rng(devices=devices):
                score = float(np.mean([
                    row["accuracy_pct"]
                    for row in evaluate(opts, candidate, val, val_labels, n_way, device)
                ]))
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite LEXNet validation accuracy")
        if device.type == "cuda":
            reset_peak(device)
        history.append(
            {"epoch": int(epoch), "phase": phase, "accuracy_pct": score}
        )
        if score > best_score:
            best_state, best_score, best_epoch, bad = (
                source_snapshot(model, labels),
                score,
                int(epoch),
                0,
            )
        else:
            bad += 1
        print(
            f"validation epoch={epoch} phase={phase} accuracy={score:.2f}%",
            flush=True,
        )
        return bool(args.val_patience and bad >= args.val_patience)

    for epoch in range(1, args.source_epochs + 1):
        completed_epochs = epoch
        segment_epoch += 1
        phase = "warm" if segment_epoch < args.source_warm_epochs else "joint"
        stage(model, phase)
        active_opt = warm_opt if phase == "warm" else joint_opt
        loss = source_epoch(
            model,
            active_opt,
            b,
            a,
            y,
            args,
            device,
            rng,
            epoch=epoch,
            phase=phase,
        )
        if phase == "joint":
            scheduler.step()

        if getattr(args, "supervised", False):
            validate(epoch, phase)
        pushed = False
        grew = False
        if is_source_push_epoch(epoch, args):
            # Push only against clean original source Flows, as upstream does.
            model, grew = push(
                model,
                tensor(b),
                tensor(y),
                device,
                args.source_batch_size,
                grow=args.grow_source,
                cap=args.max_prototypes or None,
                epoch_number=epoch,
            )
            pushed = True
            if grew:
                # Upstream rebuilds the model after prototype growth and starts
                # a new warm/joint segment with fresh optimizer state.
                owners = proto_owners(model)
                model = build_model(n, owners, device)
                warm_opt, joint_opt, head_opt, scheduler = source_optimizers(
                    model, args
                )
                segment_epoch = 0
            elif args.source_push_last_epochs:
                stage(model, "head")
                for head_epoch in range(1, args.source_push_last_epochs + 1):
                    source_epoch(
                        model,
                        head_opt,
                        b,
                        a,
                        y,
                        args,
                        device,
                        rng,
                        epoch=epoch,
                        phase=f"push-head-{head_epoch}",
                    )
                    head_epochs += 1
                    if getattr(args, "supervised", False):
                        validate(epoch, f"push-head-{head_epoch}")

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.source_epochs:
            print(
                f"source epoch {epoch}/{args.source_epochs} "
                f"phase={phase} loss={loss:.4f} P={len(proto_owners(model))}",
                flush=True,
            )

        if val is not None and not getattr(args, "supervised", False) and (
            epoch == 1
            or epoch % args.val_every == 0
            or epoch == args.source_epochs
            or pushed
        ):
            if validate(epoch, "post-push" if pushed else phase):
                break

    sync(device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model = build_model(n, best_state["prototype_owners"], device)
        model.features.load_state_dict(best_state["features"])
        with torch.no_grad():
            model.prototype_vectors.copy_(best_state["prototype_vectors"])
        model.last_layer.load_state_dict(best_state["last_layer"])
    stats = dict(
        source_schedule=SOURCE_SCHEDULE_VERSION,
        source_epochs_requested=int(args.source_epochs),
        source_epochs_completed=int(completed_epochs),
        source_warm_epochs=int(args.source_warm_epochs),
        source_push_freq=int(args.source_push_freq),
        source_push_start=int(args.source_push_start),
        source_push_last_epochs=int(args.source_push_last_epochs),
        source_batch_size=int(args.source_batch_size),
        joint_lr_step_size=int(args.joint_lr_step_size),
        gamma_lr=float(args.gamma_lr),
        validation=dict(
            best_epoch=best_epoch,
            best_validation_accuracy_pct=best_score if best_state is not None else None,
            validation_history=history,
        ),
        gpu_hours=elapsed / 3600 if device.type == "cuda" else None,
        source_wall_seconds=elapsed,
        train_peak_memory_gb=max(source_peak, peak(device))
        if device.type == "cuda"
        else None,
        source_model_params_m=count(model) / 1e6,
        source_prototypes=len(proto_owners(model)),
        source_prototype_owners=[int(x) for x in proto_owners(model)],
        source_prototypes_per_class={
            int(i): int(proto_owners(model).count(i)) for i in range(n)
        },
        source_head_epochs=int(head_epochs),
    )
    # Preserve the complete source classifier knowledge for target episodes.
    state = {
        "features": {
            k: v.detach().cpu().clone() for k, v in model.features.state_dict().items()
        },
        "prototype_vectors": model.prototype_vectors.detach().cpu().clone(),
        "last_layer": {
            k: v.detach().cpu().clone()
            for k, v in model.last_layer.state_dict().items()
        },
        "prototype_owners": [int(x) for x in proto_owners(model)],
        "source_labels": [int(x) for x in labels],
    }

    return state, stats


def direct_metrics(model, data, labels, device, batch_size):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
    x, _, y = source_arrays(data, labels)
    was_training = model.training
    model.eval()
    pred = []
    with torch.no_grad():
        for start in range(0, len(y), batch_size):
            logits, _ = model(tensor(x[start:start + batch_size], device))
            pred.extend(logits.argmax(dim=1).cpu().tolist())
    model.train(was_training)
    ids = list(range(len(labels)))
    return {"accuracy_pct": float(100 * accuracy_score(y, pred)),
            "balanced_accuracy_pct": float(100 * balanced_accuracy_score(y, pred)),
            "global_labels": list(labels),
            "confusion_matrix": confusion_matrix(y, pred, labels=ids).tolist(),
            "classification_report": classification_report(y, pred, labels=ids,
                target_names=[str(c) for c in labels], output_dict=True, zero_division=0)}


def supervised_run(args, outer_train, raw_test, labels, split_stats):
    fit_raw, val_raw = {}, {}
    for label in labels:
        b, a = outer_train[label]
        fi, vi = validation_indices(len(b), label, args.val_fraction, args.split_seed, 1, fit_required=1)
        fit_raw[label] = (b[fi], a[fi])
        val_raw[label] = (b[vi], a[vi])
        split_stats[str(label)].update(fit_flows=len(fi), validation_flows=len(vi))
    update_experiment_data(
        args.output_dir,
        {
            "split": {
                "protocol": "full_supervised_validation_selected",
                "train_fraction": args.train_fraction,
                "validation_fraction": args.val_fraction,
                "split_seed": args.split_seed,
                "statistics": split_stats,
                "fit_flows": {str(c): len(fit_raw[c][0]) for c in labels},
                "validation_flows": {str(c): len(val_raw[c][0]) for c in labels},
                "test_flows": {str(c): len(raw_test[c][0]) for c in labels},
                "labels": list(labels),
            }
        },
    )
    print("[SUPERVISED SPLIT] " + json.dumps(split_stats, sort_keys=True))
    if args.prepare_only:
        return
    scalers = fit_scalers(fit_raw, labels)
    fit, val, test = (normalized_pool(pool, scalers) for pool in (fit_raw, val_raw, raw_test))
    device = torch.device(args.device)
    state, stats = source_train(args, fit, labels, device, val, labels, len(labels))
    model = build_model(len(labels), state["prototype_owners"], device)
    model.features.load_state_dict(state["features"])
    with torch.no_grad():
        model.prototype_vectors.copy_(state["prototype_vectors"])
    model.last_layer.load_state_dict(state["last_layer"])
    result = {"protocol": "full_supervised_validation_selected", "split": split_stats,
              "training": stats, "test": direct_metrics(model, test, labels, device, args.source_batch_size),
              "config": vars(args)}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"source_model": state, "global_labels": labels,
                "scalers": [{"scale": sc.scale_.tolist(), "offset": sc.min_.tolist()} for sc in scalers]},
               out / "checkpoint-best.pt")
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


def initialize_target_from_source(args, source_state, chosen_labels, n, device):
    """Initialize a target episode with its matching source prototypes/head.

    `chosen_labels` contains dataset-global IDs, while the episode's labels are
    remapped to 0..N-1.  Map those IDs explicitly so randomly ordered episodes
    never receive another class's prototypes.
    """
    transfer = bool(args.source_prototype_transfer)
    source_labels = [int(x) for x in source_state["source_labels"]]
    source_label_to_local = {label: i for i, label in enumerate(source_labels)}
    source_owners = [int(x) for x in source_state["prototype_owners"]]

    target_owners = []
    prototype_pairs = []  # (source prototype index, target prototype index)
    target_class_prototypes = {}
    class_pairs = []  # (source-local class, target-local class)

    for target_local, global_label in enumerate(chosen_labels):
        source_local = source_label_to_local.get(int(global_label))
        source_indices = (
            [i for i, owner in enumerate(source_owners) if owner == source_local]
            if transfer and source_local is not None
            else []
        )

        if source_indices:
            target_indices = []
            for source_index in source_indices:
                target_index = len(target_owners)
                target_owners.append(target_local)
                target_indices.append(target_index)
                prototype_pairs.append((source_index, target_index))
            target_class_prototypes[target_local] = list(
                zip(source_indices, target_indices)
            )
            class_pairs.append((source_local, target_local))
        else:
            # Fallback for custom target-only classes. Under the normal
            # single-pool protocol, source and target class sets are identical
            start = len(target_owners)
            target_owners.extend([target_local] * args.prototypes)
            target_class_prototypes[target_local] = [
                (None, i) for i in range(start, len(target_owners))
            ]

    if not target_owners:
        raise ValueError("Cannot initialize target model without prototypes")

    model = build_model(n, target_owners, device)
    model.features.load_state_dict(source_state["features"])

    transferred = 0
    if transfer and prototype_pairs:
        source_vectors = source_state["prototype_vectors"]
        if (
            source_vectors.ndim != model.prototype_vectors.ndim
            or source_vectors.shape[1:] != model.prototype_vectors.shape[1:]
        ):
            raise ValueError(
                "Source/target prototype shape mismatch: "
                f"{tuple(source_vectors.shape)} vs "
                f"{tuple(model.prototype_vectors.shape)}"
            )

        source_head = source_state["last_layer"]
        source_weight = source_head.get("weight")
        if source_weight is None:
            raise ValueError("Source checkpoint has no last_layer.weight")
        if source_weight.shape != (len(source_labels), len(source_owners)):
            raise ValueError(
                "Source classifier shape does not match source labels/prototypes: "
                f"{tuple(source_weight.shape)}"
            )

        with torch.no_grad():
            for source_index, target_index in prototype_pairs:
                model.prototype_vectors[target_index].copy_(
                    source_vectors[source_index].to(
                        device=model.prototype_vectors.device,
                        dtype=model.prototype_vectors.dtype,
                    )
                )
                transferred += 1

            # Copy the matching source class row and only its corresponding
            # prototype columns into the episode-local classifier
            # Preserve the full selected-class classifier submatrix, not only
            # the within-class diagonal blocks.  LEXNet's source head has
            # weights from every selected prototype to every selected class
            source_columns = [src for src, _ in prototype_pairs]
            target_columns = [dst for _, dst in prototype_pairs]
            target_column_index = torch.as_tensor(
                target_columns,
                device=model.last_layer.weight.device,
                dtype=torch.long,
            )
            for source_local, target_local in class_pairs:
                target_row = model.last_layer.weight[target_local]
                target_row.index_copy_(
                    0,
                    target_column_index,
                    source_weight[source_local, source_columns].to(
                        device=target_row.device, dtype=target_row.dtype
                    ),
                )

                source_bias = source_head.get("bias")
                if model.last_layer.bias is not None and source_bias is not None:
                    model.last_layer.bias[target_local] = source_bias[source_local].to(
                        device=model.last_layer.bias.device,
                        dtype=model.last_layer.bias.dtype,
                    )

    transfer_info = {
        "source_prototypes_transferred": int(transferred),
        "source_prototype_transfer": bool(transfer and transferred > 0),
    }
    return model, transfer_info


def adapt(args, source_state, chosen_labels, n, sb, sy, device):
    global _BATCH_LOG_CONTEXT
    model, transfer_info = initialize_target_from_source(
        args, source_state, chosen_labels, n, device
    )
    opt = optimizer(model, args.ft_lr, args.ft_proto_lr, args.ft_head_lr)
    # Initial class-specific projection from labeled support set
    clean = tensor(sb, device)
    y = tensor(sy, device)
    model, _ = push(model, clean, y, device, args.batch_size)

    for step in range(1, args.ft_steps + 1):
        stage(model, "joint")
        previous_context = _BATCH_LOG_CONTEXT
        _BATCH_LOG_CONTEXT = f"fewshot support joint_step={step}/{args.ft_steps}"
        try:
            update(model, opt, sb, y)
        finally:
            _BATCH_LOG_CONTEXT = previous_context
        if step == args.ft_steps or (
            args.ft_push_every and step % args.ft_push_every == 0
        ):
            model, changed = push(
                model,
                clean,
                y,
                device,
                args.batch_size,
                grow=args.grow_target,
                cap=args.max_prototypes or None,
            )
            if changed:
                opt = optimizer(model, args.ft_lr, args.ft_proto_lr, args.ft_head_lr)

    stage(model, "head")
    for step in range(1, args.ft_head_steps + 1):
        previous_context = _BATCH_LOG_CONTEXT
        _BATCH_LOG_CONTEXT = f"fewshot support head_step={step}/{args.ft_head_steps}"
        try:
            update(model, opt, sb, y)
        finally:
            _BATCH_LOG_CONTEXT = previous_context

    # Remove stale gradients and optimizer state before query. Training peak includes them
    opt.zero_grad(set_to_none=True)
    del opt
    model.eval()

    return model, transfer_info


def evaluate(args, state, data, labels, n, device):
    # Independent RNGs for task sampling and model initialization
    records = []
    for i in range(-args.warmup, args.eval_episodes):
        tag = 0 if i >= 0 else 1
        ep_index = i if i >= 0 else -i - 1
        rng = np.random.default_rng(
            np.random.SeedSequence([args.eval_seed, tag, ep_index])
        )
        torch.manual_seed(
            int(np.random.SeedSequence([args.seed, tag, ep_index]).generate_state(1)[0])
        )
        sb, sa, sy, qb, qy, chosen_labels = episode(
            data,
            labels,
            n,
            getattr(args, "k_shot_by_class", None) or args.k_shot,
            getattr(args, "q_query_by_class", None) or args.q_query,
            rng,
        )
        if sa.shape[1] != 0:
            raise RuntimeError(
                "Clean Test invariant violated: Support contains augmented views"
            )

        # Stage clean Support and Query tensors before latency measurement
        sb, sy = tensor(sb, device), tensor(sy, device)
        xq = tensor(qb, device)
        yq = tensor(qy, device)
        sync(device)
        reset_peak(device)
        start = time.perf_counter()
        model, transfer_info = adapt(args, state, chosen_labels, n, sb, sy, device)
        sync(device)
        ad = (time.perf_counter() - start) * 1000
        am = peak(device)
        del sb, sy
        reset_peak(device)
        start = time.perf_counter()

        with torch.no_grad():
            bs = args.query_batch_size or len(xq)
            query_logits = []
            total_query_batches = math.ceil(len(xq) / bs)
            for batch_index, start in enumerate(range(0, len(xq), bs), 1):
                query_x = xq[start : start + bs]
                batch_logits = model(query_x)[0]
                query_logits.append(batch_logits)
                log_batch_io(
                    f"fewshot query episode={i} batch={batch_index}/{total_query_batches}",
                    query_x,
                    yq[start : start + bs],
                    batch_logits,
                )
            logits = torch.cat(query_logits)

        sync(device)
        qt = (time.perf_counter() - start) * 1000
        qm = peak(device)
        micro_acc = float((logits.argmax(1) == yq).float().mean()) * 100
        acc = float(class_balanced_accuracy(logits, yq)) * 100
        row = dict(
            episode=i,
            global_classes=" ".join(map(str, chosen_labels)),
            accuracy_pct=acc,
            micro_accuracy_pct=micro_acc,
            adaptation_ms=ad,
            query_ms_per_episode=qt,
            adaptation_peak_memory_gb=am,
            query_peak_memory_gb=qm,
            target_params_m=count(model) / 1e6,
            target_registered_params_m=sum(p.numel() for p in model.parameters()) / 1e6,
            prototypes=len(proto_owners(model)),
            source_prototypes_transferred=transfer_info[
                "source_prototypes_transferred"
            ],
            source_prototype_transfer=transfer_info["source_prototype_transfer"],
        )

        if i >= 0:
            records.append(row)
        if i >= 0 and (i == 0 or (i + 1) % args.log_every == 0):
            print(f"episode {i + 1}: acc={acc:.2f}%", flush=True)
        del model, logits, xq, yq

    return records


def signature(args, data, labels):
    keys = (
        "dataset",
        "seed",
        "data_seed",
        "include_udp",
        "seqlen",
        "packet_limit",
        "drop_seq_len",
        "pcap_backend",
        "idle_timeout",
        "active_timeout",
        "deduplicate",
        "train_fraction",
        "split_seed",
        "tcp_aug",
        "aug_probability",
        "aug_variants",
        "aug_seed",
        "source_epochs",
        "source_warm_epochs",
        "source_push_freq",
        "source_push_start",
        "source_push_last_epochs",
        "source_batch_size",
        "batch_log_every",
        "joint_lr_step_size",
        "gamma_lr",
        "val_fraction",
        "val_every",
        "val_episodes",
        "val_patience",
        "k_shot",
        "q_query",
        "n_way",
        "test_labels",
        "eval_seed",
        "ft_steps",
        "ft_lr",
        "ft_proto_lr",
        "ft_head_lr",
        "ft_head_steps",
        "ft_push_every",
        "grow_target",
        "source_lr",
        "source_proto_lr",
        "source_head_lr",
        "batch_size",
        "grow_source",
        "max_prototypes",
        "prototypes",
        "device",
    )
    signature_values = {k: getattr(args, k) for k in keys}
    signature_values.update(
        adaptive_query=bool(getattr(args, "adaptive_query", False)),
        k_shot_by_class=getattr(args, "k_shot_by_class", None),
        q_query_by_class=getattr(args, "q_query_by_class", None),
        expiration_check_interval=pc.DARKFLOW_EXPIRATION_CHECK_INTERVAL,
        source_schedule=SOURCE_SCHEDULE_VERSION,
    )
    h = hashlib.sha256(
        json.dumps(signature_values, sort_keys=True, default=str).encode()
    )
    h.update(str(labels).encode())
    h.update(json.dumps({"input_features": LEXNET_SOURCE_FEATURES, "input_representation": "absolute_size_plus_direction"}, sort_keys=True).encode())
    h.update(Path(__file__).read_bytes())
    device = torch.device(args.device)
    h.update(
        str(
            (
                torch.__version__,
                torch.version.cuda,
                torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            )
        ).encode()
    )

    # Include exact normalized source arrays and upstream implementation
    for label in labels:
        for arr in data[label]:
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
    for p in (
        "models/lexnet.py",
        "models/lexnet_backbone.py",
        "utils/model_loading.py",
    ):
        h.update((Path(args.lexnet_root) / p).read_bytes())

    return h.hexdigest()


def summarize(rows, stats, args, n, train_labels, test_labels, split_stats, device):
    avg = lambda k: float(np.mean([r[k] for r in rows]))
    maxval = lambda k: max(r[k] for r in rows) if rows[0][k] is not None else None
    acc = np.asarray([r["accuracy_pct"] for r in rows])
    std = float(acc.std(ddof=1)) if len(acc) > 1 else 0.0
    am = maxval("adaptation_peak_memory_gb")
    qm = maxval("query_peak_memory_gb")
    res = dict(
        method="LEXNet",
        input_features=list(LEXNET_SOURCE_FEATURES),
        input_representation="absolute_packet_size_plus_direction",
        dataset=args.dataset,
        n_way=n,
        k_shot=args.k_shot,
        q_query=args.q_query,
        **query_metadata(args),
        tcp_aug=args.tcp_aug,
        include_udp=bool(args.include_udp),
        pcap_flow_mode=pc.FLOW_MODE,
        pcap_backend=args.pcap_backend,
        idle_timeout=args.idle_timeout,
        active_timeout=getattr(args, "active_timeout", 120),
        deduplicate=args.deduplicate,
        meta_model_params_m=None,
        **stats,
        target_params_m=avg("target_params_m"),
        target_params_min_m=min(r["target_params_m"] for r in rows),
        target_params_max_m=maxval("target_params_m"),
        target_registered_params_m=avg("target_registered_params_m"),
        target_prototypes_mean=avg("prototypes"),
        source_prototype_transfer=args.source_prototype_transfer,
        source_prototypes_transferred_mean=avg("source_prototypes_transferred"),
        accuracy_pct=float(acc.mean()),
        micro_accuracy_pct=avg("micro_accuracy_pct"),
        episode_accuracy_std_pct=std,
        accuracy_ci95_halfwidth_pct=1.96 * std / math.sqrt(len(acc)),
        adaptation_ms=avg("adaptation_ms"),
        query_ms_per_episode=avg("query_ms_per_episode"),
        adaptation_gpu_hours=sum(r["adaptation_ms"] for r in rows) / 3.6e6
        if device.type == "cuda"
        else None,
        adaptation_peak_memory_gb=am,
        query_peak_memory_gb=qm,
        eval_peak_memory_gb=max(am, qm) if am is not None else None,
        peak_memory_gb=stats["train_peak_memory_gb"],
        train_labels=train_labels,
        test_labels=test_labels,
        data_split=split_stats,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch_version=torch.__version__,
        train_tcp_aug=bool(args.tcp_aug),
        test_tcp_aug=False,
        test_augmented_samples=0,
        test_support_augmented=False,
        test_query_augmented=False,
        augmentation_protocol="source_train_only_aug_clean_support_clean_query",
        split_protocol="original_flow_train_test_and_episode_disjoint",
        episode_protocol="support_query_disjoint_by_original_flow_id",
        config=vars(args),
    )

    for k in ("adaptation_ms", "query_ms_per_episode"):
        for pct in (50, 95):
            res[f"{k}_p{pct}"] = float(np.percentile([r[k] for r in rows], pct))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fmt = lambda x: "N/A" if x is None else f"{x:.4f}"
    cells = [
        fmt(res[k])
        for k in (
            "meta_model_params_m",
            "target_params_m",
            "gpu_hours",
            "adaptation_ms",
            "query_ms_per_episode",
            "peak_memory_gb",
        )
    ]
    (out / "efficiency_row.tex").write_text(
        r"LEXNet \cite{fauvel2023lightweight} & " + " & ".join(cells) + r" \\" + "\n"
    )
    (out / "accuracy_cell.tex").write_text(f"{res['accuracy_pct']:.2f}\n")
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "accuracy_pct",
                    "target_params_m",
                    "gpu_hours",
                    "adaptation_ms",
                    "query_ms_per_episode",
                    "peak_memory_gb",
                )
            },
            indent=2,
        )
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir-exact", action="store_true", help="Use a fresh exact run directory (launcher use)")
    p.add_argument("--pcap-backend", choices=("darkflow",), default="darkflow")
    p.add_argument(
        "--dataset", choices=["cicdarknet", "tcub", "safesurf2025", "sc"], default="sc"
    )
    for k in (
        "data-pcap-dir",
        "cache-dir",
        "output-dir",
        "source-checkpoint",
        "train-labels",
        "test-labels",
        "label-map",
    ):
        p.add_argument("--" + k, default="")

    p.add_argument("--lexnet-root", default=str(Path(__file__).resolve().parent))
    p.add_argument("--hypertor-root", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-udp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to UDP and ICMP flows; default is TCP-only for Tor traffic",
    )
    p.add_argument("--tcp-aug", action="store_true")
    p.add_argument("--nagle", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shift", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--loss", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grow-target", action="store_true")
    p.add_argument("--grow-source", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--source-prototype-transfer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Transfer source prototypes and the selected classifier submatrix into each target episode",
    )
    p.add_argument("--retrain-source", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--reference-smoke-test", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--supervised", action="store_true", help="Full labeled Train; direct validation and Test, no episodic adaptation")
    for k, v in dict(
        n_way=0,
        k_shot=10,
        q_query=15,
        samples_per_label=0,
        drop_seq_len=int(os.environ.get("MIN_FLOW_PACKETS", "16")),
        data_seed=2026,
        split_seed=2026,
        seed=2026,
        eval_seed=2027,
        aug_seed=2000,
        aug_variants=2,
        prototypes=1,
        max_prototypes=0,
        source_epochs=1000,
        source_warm_epochs=5,
        source_push_freq=20,
        source_push_start=10,
        source_push_last_epochs=20,
        source_batch_size=1024,
        batch_size=64,
        batch_log_every=1,
        ft_steps=20,
        ft_push_every=0,
        ft_head_steps=5,
        eval_episodes=1024,
        warmup=50,
        query_batch_size=0,
        log_every=100,
    ).items():
        option = "--" + k.replace("_", "-")
        if k == "drop_seq_len":
            p.add_argument(option, "--min-flow-packets", dest=k, type=int, default=v)
        else:
            p.add_argument(option, type=int, default=v)

    p.add_argument(
        "--seqlen", "--seq-len", type=int, default=20,
        help="LEXNet packet-sequence length (16..1024); default: 20",
    )
    p.add_argument(
        "--packet-limit", type=int, default=None,
        help="Maximum raw packets stored per flow; defaults to --seqlen and must be >= it",
    )

    p.add_argument("--active-timeout", type=int, default=120)
    for k, v in dict(
        idle_timeout=120.0,
        train_fraction=0.8,
        aug_probability=0.5,
        source_lr=0.001,
        source_proto_lr=0.1,
        source_head_lr=0.01,
        gamma_lr=0.5,
        ft_lr=0.001,
        ft_proto_lr=0.01,
        ft_head_lr=0.01,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=float, default=v)

    p.add_argument(
        "--adaptive-query",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt K/Q independently per class to fit disjoint original-flow pools.",
    )
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument(
        "--joint-lr-step-size",
        type=int,
        default=100,
        help="Joint-phase StepLR interval in epochs (upstream default: 100).",
    )
    p.add_argument(
        "--val-every",
        type=int,
        default=10,
        help="Run episodic validation every N source epochs; 0 is not supported.",
    )
    p.add_argument("--val-episodes", type=int, default=16)
    p.add_argument(
        "--val-patience",
        type=int,
        default=0,
        help="Stop after this many validation checks without improvement; 0 disables early stopping.",
    )
    return p


def smoke(args, reference=False):
    global build_model

    if reference:

        class Ref(nn.Module):
            def __init__(self, n, owners):
                super().__init__()
                self.nbclass = n
                self.prototype_shape = (len(owners), C, 1, 1)
                self.prototype_class_identity = F.one_hot(
                    torch.tensor(owners), n
                ).float()
                self.features = nn.Sequential(
                    nn.Conv2d(1, C, 3, padding=1), nn.BatchNorm2d(C), nn.Sigmoid()
                )
                self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape))
                self.ones = nn.Parameter(
                    torch.ones(self.prototype_shape), requires_grad=False
                )
                self.last_layer = nn.Linear(len(owners), n, bias=False)

            def push_forward(self, x):
                z = self.features(x)
                p = self.prototype_vectors
                d = F.relu(
                    F.conv2d(z * z, self.ones)
                    - 2 * F.conv2d(z, p)
                    + p.square().sum((1, 2, 3))[None, :, None, None]
                )
                return z, d

            def forward(self, x):
                _, d = self.push_forward(x)
                d = d.flatten(2).min(2).values
                return self.last_layer(torch.log((d + 1) / (d + 1e-4))), d

        build_model = lambda n, owners, device: Ref(n, owners).to(device)

    torch.set_num_threads(1)
    device = torch.device(args.device if not reference else "cpu")
    rng = np.random.default_rng(9)
    labels = [0, 1, 2, 3, 5, 6, 7]
    raw = {
        k: (
            rng.integers(-1500, 1500, (20, T)).astype(np.float32),
            rng.integers(-1500, 1500, (20, 2, T)).astype(np.float32),
        )
        for k in labels
    }
    scalers = fit_scalers(raw, labels)
    data = normalized_pool(raw, scalers)
    z = raw[0][0]
    expected = np.concatenate(
        [scalers[0].transform(abs(z)), scalers[1].transform(np.sign(z))], axis=1
    ).reshape(len(z), 1, T, 2, order="F")
    np.testing.assert_allclose(data[0][0], expected)

    args.source_epochs = 2
    args.source_warm_epochs = 2
    args.source_push_freq = 1
    args.source_push_start = 1
    args.source_push_last_epochs = 1
    args.source_batch_size = 16
    args.ft_steps = 2
    args.ft_head_steps = 1
    args.k_shot = 2
    args.q_query = 2
    args.eval_episodes = 2
    args.warmup = 1
    args.batch_size = 16
    state, stats = source_train(args, data, labels, device)
    clean_test_data = {
        label: (
            base,
            np.empty((len(base), 0, 1, T, 2), dtype=np.float32),
        )
        for label, (base, _views) in data.items()
    }

    before = {k: v.clone() for k, v in state["features"].items()}
    source_vectors_before = state["prototype_vectors"].clone()
    source_head_before = {k: v.clone() for k, v in state["last_layer"].items()}
    # Exercise a non-sorted, partial episode to verify global-to-local class
    # remapping and that both prototype tensors and matching head columns copy
    probe, probe_info = initialize_target_from_source(args, state, [7, 0, 3], 3, device)
    if args.source_prototype_transfer:
        selected_source_classes = [labels.index(x) for x in [7, 0, 3]]
        selected_source_columns = [
            i
            for source_class in selected_source_classes
            for i, owner in enumerate(state["prototype_owners"])
            if owner == source_class
        ]
        assert probe_info["source_prototypes_transferred"] == len(
            selected_source_columns
        )
        target_columns = list(range(len(proto_owners(probe))))
        for target_local, global_label in enumerate([7, 0, 3]):
            source_local = labels.index(global_label)
            source_indices = [
                i
                for i, owner in enumerate(state["prototype_owners"])
                if owner == source_local
            ]
            target_indices = [
                i
                for i, owner in enumerate(proto_owners(probe))
                if owner == target_local
            ]
            assert len(source_indices) == len(target_indices)
            for source_index, target_index in zip(source_indices, target_indices):
                assert torch.equal(
                    probe.prototype_vectors[target_index].detach().cpu(),
                    source_vectors_before[source_index],
                )
            # Check the entire selected classifier submatrix, including
            # cross-class weights between the selected source prototypes
            assert torch.equal(
                probe.last_layer.weight[target_local, target_columns].detach().cpu(),
                source_head_before["weight"][source_local, selected_source_columns],
            )
    else:
        assert probe_info["source_prototypes_transferred"] == 0
    del probe

    rows = evaluate(args, state, clean_test_data, labels, 7, device)
    assert all(torch.equal(before[k], v) for k, v in state["features"].items())
    assert torch.equal(source_vectors_before, state["prototype_vectors"])
    assert all(
        torch.equal(source_head_before[k], v) for k, v in state["last_layer"].items()
    )
    assert all(0 <= r["accuracy_pct"] <= 100 and r["target_params_m"] > 0 for r in rows)
    if args.source_prototype_transfer:
        assert all(r["source_prototypes_transferred"] > 0 for r in rows)
    else:
        assert all(r["source_prototypes_transferred"] == 0 for r in rows)
    m = build_model(8, list(range(8)), device)

    print(
        "8-way learned parameters:",
        count(m),
        "all registered:",
        sum(p.numel() for p in m.parameters()),
    )
    print(
        "REFERENCE smoke test passed"
        if reference
        else "UPSTREAM LEXNet smoke test passed"
    )


def main():
    args = parser().parse_args()
    configure_batch_logging(args.batch_log_every)
    configure_sequence_length(args.seqlen)
    if args.packet_limit is None:
        args.packet_limit = T
    if not T <= args.packet_limit <= MAX_SEQLEN:
        raise ValueError(
            f"--packet-limit must be between --seqlen ({T}) and {MAX_SEQLEN}"
        )
    if not 1 <= args.drop_seq_len <= T:
        raise ValueError(
            f"--drop-seq-len/--min-flow-packets must be between 1 and --seqlen ({T})"
        )
    sys.path.insert(0, str(Path(args.lexnet_root).resolve()))
    if args.hypertor_root:
        sys.path.insert(1, str(Path(args.hypertor_root).resolve()))

    logging.basicConfig(level=logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.smoke_test or args.reference_smoke_test:
        return smoke(args, args.reference_smoke_test)
    if not all((args.data_pcap_dir, args.cache_dir, args.output_dir)):
        raise ValueError("Specify --data-pcap-dir --cache-dir --output-dir")
    args.output_dir = str(resolve_output_dir(args.output_dir, exact=args.output_dir_exact))
    start_experiment(
        args.output_dir,
        method="LEXNet",
        dataset=args.dataset,
        config=vars(args),
        model_input={
            "feature_names": list(LEXNET_SOURCE_FEATURES),
            "representation": "absolute_packet_size_plus_direction",
            "layout": "NCHW",
            "channels": len(LEXNET_SOURCE_FEATURES),
            "sequence_length": args.seqlen,
            "packet_limit": args.packet_limit,
        },
    )
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("--train-fraction must be strictly between 0 and 1")
    if args.samples_per_label < 0:
        raise ValueError(
            "--samples-per-label must be nonnegative (0 means all eligible flows)"
        )
    if not (
        0 <= args.aug_probability <= 1
        and args.aug_variants >= 1
        and args.packet_limit >= T
        and 1 <= args.drop_seq_len <= T
        and args.prototypes >= 1
        and args.max_prototypes >= 0
        and (args.max_prototypes == 0 or args.prototypes <= args.max_prototypes)
    ):
        raise ValueError("Invalid augmentation/prototype configuration")
    if args.tcp_aug and not any((args.nagle, args.shift, args.loss)):
        raise ValueError(
            "--tcp-aug requires at least one of --nagle, --shift, or --loss"
        )
    if (
        min(
            args.source_epochs,
            args.source_batch_size,
            args.source_push_freq,
            args.joint_lr_step_size,
            args.ft_steps,
            args.eval_episodes,
            args.batch_size,
            args.log_every,
            args.k_shot,
            args.q_query,
        )
        <= 0
        or min(
            args.source_warm_epochs,
            args.source_push_start,
            args.source_push_last_epochs,
            args.warmup,
            args.ft_head_steps,
            args.ft_push_every,
            args.query_batch_size,
        )
        < 0
        or args.val_every < 1
        or args.val_episodes < 1
        or args.val_patience < 0
    ):
        raise ValueError("Invalid training/evaluation counts")

    min_test_flows = 1 if getattr(args, "supervised", False) else required_test_flows(
        args.k_shot,
        args.q_query,
        adaptive_k=getattr(args, "adaptive_query", False),
    )
    raw_pool = load_pool(args, args.tcp_aug)
    train_labels = parse_labels(args.train_labels, raw_pool)
    test_labels = parse_labels(args.test_labels, raw_pool)
    split_labels = sorted(set(train_labels) | set(test_labels))
    raw_train, raw_test, split_stats = split_pool(
        {k: raw_pool[k] for k in split_labels},
        args.train_fraction,
        args.split_seed,
        min_test_flows,
    )
    n = args.n_way or len(test_labels)
    if not 2 <= n <= min(len(test_labels), len(train_labels)):
        raise ValueError(
            "N-way must be at least 2 and no larger than both source and target class counts"
        )

    if args.supervised:
        if args.tcp_aug or train_labels != test_labels or not args.val_fraction:
            raise ValueError("Native supervised mode requires clean data, identical class sets and a nonempty validation split")
        update_experiment_data(
            args.output_dir,
            {
                "pcap_root": str(Path(args.data_pcap_dir).expanduser().resolve()),
                "cache_dir": str(Path(args.cache_dir).expanduser().resolve()),
                "pcap_backend": args.pcap_backend,
                "pcap_flow_mode": pc.FLOW_MODE,
                "include_udp": bool(args.include_udp),
                "idle_timeout": args.idle_timeout,
                "active_timeout": getattr(args, "active_timeout", 120),
                "deduplicate": bool(args.deduplicate),
                "split": {
                    "protocol": "full_supervised_validation_selected",
                    "train_fraction": args.train_fraction,
                    "validation_fraction": args.val_fraction,
                    "split_seed": args.split_seed,
                    "statistics": split_stats,
                    "outer_train_flows": {str(c): len(raw_train[c][0]) for c in train_labels},
                    "test_flows": {str(c): len(raw_test[c][0]) for c in test_labels},
                    "train_labels": train_labels,
                    "test_labels": test_labels,
                },
            },
        )
        result = supervised_run(args, raw_train, raw_test, train_labels, split_stats)
        finish_experiment(
            args.output_dir,
            result_file=None if args.prepare_only else "result.json",
            status="prepared" if args.prepare_only else "completed",
        )
        return result

    apply_adaptive_query(
        args,
        {k: len(raw_train[k][0]) for k in split_labels},
        {k: len(raw_test[k][0]) for k in test_labels},
        val_fraction=args.val_fraction,
    )
    k_by_class = args.k_shot_by_class or args.k_shot
    q_by_class = args.q_query_by_class or args.q_query

    for k in test_labels:
        required = count_for_class(k_by_class, k) + count_for_class(q_by_class, k)
        if len(raw_test[k][0]) < required:
            raise ValueError(
                f"class {k} has {len(raw_test[k][0])} Test Flows, but its "
                f"disjoint {count_for_class(k_by_class, k)}-shot/"
                f"{count_for_class(q_by_class, k)}-query episode requires "
                f"{required}. Increase --samples-per-label or adjust --train-fraction."
            )

    fit_raw, val_raw = {}, {}
    if args.val_every < 1 or args.val_episodes < 1 or args.val_patience < 0:
        raise ValueError("Invalid validation configuration")
    for k in split_labels:
        b, a = raw_train[k]
        fi, vi = validation_indices(
            len(b),
            k,
            args.val_fraction,
            args.split_seed,
            count_for_class(k_by_class, k) + count_for_class(q_by_class, k),
        )
        fit_raw[k] = (b[fi], a[fi])
        val_raw[k] = (b[vi], np.empty((len(vi), 0, T), dtype=np.float32))
        split_stats[str(k)].update(fit_flows=len(fi), validation_flows=len(vi))
    scalers = fit_scalers(fit_raw, train_labels)
    train = normalized_pool({k: fit_raw[k] for k in train_labels}, scalers)
    val = (
        normalized_pool({k: val_raw[k] for k in train_labels}, scalers)
        if args.val_fraction
        else None
    )
    test = normalized_pool({k: raw_test[k] for k in test_labels}, scalers)
    if any(test[k][1].shape[1] != 0 for k in test_labels):
        raise RuntimeError(
            "Clean Test invariant violated: Test contains augmentation views"
        )
    update_experiment_data(
        args.output_dir,
        {
            "pcap_root": str(Path(args.data_pcap_dir).expanduser().resolve()),
            "cache_dir": str(Path(args.cache_dir).expanduser().resolve()),
            "pcap_backend": args.pcap_backend,
            "pcap_flow_mode": pc.FLOW_MODE,
            "include_udp": bool(args.include_udp),
            "idle_timeout": args.idle_timeout,
            "active_timeout": getattr(args, "active_timeout", 120),
            "deduplicate": bool(args.deduplicate),
            "split": {
                "protocol": "original_flow_train_test_and_episode_disjoint",
                "train_fraction": args.train_fraction,
                "validation_fraction": args.val_fraction,
                "split_seed": args.split_seed,
                "statistics": split_stats,
                "train_labels": train_labels,
                "test_labels": test_labels,
                "outer_train_flows": {str(c): len(raw_train[c][0]) for c in train_labels},
                "test_flows": {str(c): len(raw_test[c][0]) for c in test_labels},
            },
        },
    )
    if args.prepare_only:
        print(json.dumps({"data_split": split_stats}, indent=2))
        print("Data prepared")
        finish_experiment(args.output_dir, result_file=None, status="prepared")
        return

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    key = signature(args, train, train_labels)
    if val is not None:
        h = hashlib.sha256(key.encode())
        for k in train_labels:
            h.update(str(k).encode())
            h.update(val[k][0].tobytes())
        key = h.hexdigest()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = (
        Path(args.source_checkpoint)
        if args.source_checkpoint
        else out / "lexnet_source.pt"
    )
    reuse_checkpoint = False
    if ckpt.is_file() and not args.retrain_source:
        obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        if obj.get("signature") == key and "source_model" in obj:
            state, stats = obj["source_model"], obj["metrics"]
            required = {
                "features",
                "prototype_vectors",
                "last_layer",
                "prototype_owners",
                "source_labels",
            }
            if not required.issubset(state):
                raise ValueError(
                    "Source checkpoint has an incomplete transferred-model state; "
                    "rerun with --retrain-source"
                )
            reuse_checkpoint = True
            print(
                "Reusing full source checkpoint (backbone + prototypes + head)",
                ckpt,
                flush=True,
            )
        elif "source_model" not in obj:
            # Previous versions saved only `backbone`; they cannot support
            # prototype transfer. Rebuild once and replace the legacy file
            logging.warning(
                "Legacy source checkpoint contains only the backbone; "
                "retraining once to save prototypes and classifier weights: %s",
                ckpt,
            )
        else:
            old_metrics = obj.get("metrics", {})
            old_schedule = old_metrics.get("source_schedule")
            if old_schedule != SOURCE_SCHEDULE_VERSION:
                logging.warning(
                    "Source checkpoint uses the obsolete step-based LEXNet "
                    "few-shot schedule (%r); retraining with the upstream "
                    "epoch-based schedule.",
                    old_schedule,
                )
            else:
                raise ValueError(
                    "Source checkpoint configuration/data mismatch: change path or --retrain-source"
                )

    if not reuse_checkpoint:
        state, stats = source_train(
            args,
            train,
            train_labels,
            device,
            val,
            train_labels,
            min(n, len(train_labels)),
        )
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                signature=key,
                source_model=state,
                # Keep a readable backbone alias for existing inspection tools
                backbone=state["features"],
                metrics=stats,
                source_labels=train_labels,
                scaler_params=[
                    dict(scale=s.scale_.tolist(), offset=s.min_.tolist())
                    for s in scalers
                ],
            ),
            ckpt,
        )

    # GPU-resident initialization: no disk I/O or host transfer of source
    # backbone/prototypes/head inside target adaptation
    state = {
        "features": {k: v.to(device) for k, v in state["features"].items()},
        "prototype_vectors": state["prototype_vectors"].to(device),
        "last_layer": {k: v.to(device) for k, v in state["last_layer"].items()},
        "prototype_owners": list(state["prototype_owners"]),
        "source_labels": list(state["source_labels"]),
    }
    rows = evaluate(args, state, test, test_labels, n, device)
    summarize(rows, stats, args, n, train_labels, test_labels, split_stats, device)
    finish_experiment(args.output_dir)
    _local_values = locals()
    _split_counts = {}
    for _split_name, _candidates in (
        ("outer_train", ("train_data", "train_raw")),
        ("train", ("fit_raw", "fit_data")),
        ("validation", ("val_raw", "validation_data")),
        ("test", ("test_data", "test_raw")),
    ):
        for _candidate in _candidates:
            _value = _local_values.get(_candidate)
            if isinstance(_value, dict):
                _split_counts[_split_name] = {
                    int(_label): len(_rows) for _label, _rows in _value.items()
                }
                break
    if _split_counts:
        log_dataset_splits(
            args.dataset,
            _split_counts,
            details={
                "train_fraction": getattr(args, "train_fraction", None),
                "val_fraction": getattr(args, "val_fraction", None),
                "split_seed": getattr(args, "split_seed", None),
            },
        )
    for _result_name in ("result", "summary", "results", "metrics"):
        if isinstance(_local_values.get(_result_name), dict):
            log_result(_local_values[_result_name])
            break


if __name__ == "__main__":
    """
    python lexnet_tor.py \
        --dataset sc \
        --data-pcap-dir /data/sc \
        --cache-dir /data/sc/cache \
        --output-dir ./results/debug_lexnet \
        --train-fraction 0.8 \
        --split-seed 2026 \
        --tcp-aug \
        --prepare-only
    """
    main()
