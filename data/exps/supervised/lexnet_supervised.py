"""Full supervised LEXNet training on flow-disjoint Train/Validation/Test sets.

This deliberately does not create Support/Query episodes and does not perform
test-time adaptation. It reuses the repository's native LEXNet model, objective,
prototype push, and HyperTor raw-flow feature extraction.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from supervised_common import atomic_json, train_valid_indices


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--lexnet-root", required=True, help="Original LEXNet source root (utils/)"
    )
    p.add_argument(
        "--lexnet-adapter-root",
        required=True,
        help="HyperTor adapter directory containing lexnet_tor.py",
    )
    p.add_argument("--hypertor-root", required=True)
    p.add_argument("--data-pcap-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument(
        "--dataset", required=True, choices=["cicdarknet", "tcub", "safesurf2025", "sc"]
    )
    p.add_argument("--labels", default="")
    p.add_argument("--label-map", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-udp", action=argparse.BooleanOptionalAction, default=False,
        help="Opt in to UDP and ICMP flows; default is TCP-only for Tor traffic",
    )
    p.add_argument(
        "--pcap-backend", "--pcap_backend", choices=("darkflow", "scapy"),
        default="darkflow", help="DarkFlow PCAP extraction backend",
    )
    p.add_argument("--idle-timeout", type=float, default=30.0)
    p.add_argument("--active-timeout", type=int, default=120)
    p.add_argument(
        "--seqlen", "--seq-len", type=int, default=20,
        help="LEXNet packet-sequence length (16..1024); default: 20",
    )
    p.add_argument(
        "--packet-limit", type=int, default=None,
        help="Maximum raw packets stored per flow; defaults to --seqlen and must be >= it",
    )
    p.add_argument("--samples-per-label", type=int, default=0)
    p.add_argument(
        "--min-flow-packets", "--drop-seq-len", dest="drop_seq_len", type=int, default=16
    )
    p.add_argument("--data-seed", type=int, default=2026)
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument(
        "--val-fraction", type=float, default=0.1, help="fraction of all selected flows"
    )
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--seed", type=int, default=2026)

    # Official LEXNet configuration defaults (configuration/config_1.yml).
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--warm-epochs", type=int, default=5)
    p.add_argument("--push-freq", type=int, default=20)
    p.add_argument("--push-start", type=int, default=10)
    p.add_argument("--push-last-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--prototypes", type=int, default=1)
    p.add_argument(
        "--max-prototypes",
        type=int,
        default=0,
        help="Optional per-class growth cap; 0 matches upstream (unlimited).",
    )
    p.add_argument("--grow-source", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--source-lr", type=float, default=1e-3)
    p.add_argument("--source-proto-lr", type=float, default=1e-1)
    p.add_argument("--source-head-lr", type=float, default=1e-2)
    p.add_argument("--joint-lr-step-size", type=int, default=100)
    p.add_argument("--gamma-lr", type=float, default=0.5)
    p.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="Validation interval in main training epochs; 1 matches upstream cadence.",
    )
    p.add_argument(
        "--val-patience",
        type=int,
        default=0,
        help="Optional early-stopping patience in validation events; 0 runs all epochs.",
    )
    p.add_argument("--log-every", type=int, default=1)
    return p.parse_args()


def evaluate_split(lx, model, data, labels, device, batch_size):
    b, _, y = lx.source_arrays(data, labels)
    model.eval()
    pred_all, target_all = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(y), batch_size):
            xb = torch.as_tensor(
                b[start : start + batch_size], dtype=torch.float32, device=device
            )
            yb = torch.as_tensor(
                y[start : start + batch_size], dtype=torch.long, device=device
            )
            logits, _ = model(xb)
            loss_sum += torch.nn.functional.cross_entropy(
                logits, yb, reduction="sum"
            ).item()
            pred_all.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            target_all.extend(yb.cpu().numpy().tolist())
    acc = float(accuracy_score(target_all, pred_all))
    pre, rec, f1, support = precision_recall_fscore_support(
        target_all,
        pred_all,
        labels=list(range(len(labels))),
        average="weighted",
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        target_all,
        pred_all,
        labels=list(range(len(labels))),
        average="macro",
        zero_division=0,
    )
    per_class = precision_recall_fscore_support(
        target_all,
        pred_all,
        labels=list(range(len(labels))),
        average=None,
        zero_division=0,
    )
    return {
        "count": int(len(target_all)),
        "loss": float(loss_sum / max(1, len(target_all))),
        "accuracy": acc,
        "weighted_precision": float(pre),
        "weighted_recall": float(rec),
        "weighted_f1": float(f1),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "confusion_matrix": confusion_matrix(
            target_all, pred_all, labels=list(range(len(labels)))
        ).tolist(),
        "precision_per_class": per_class[0].tolist(),
        "recall_per_class": per_class[1].tolist(),
        "f1_per_class": per_class[2].tolist(),
        "support_per_class": per_class[3].tolist(),
    }


def restore_model(lx, n, state, device):
    model = lx.build_model(n, state["prototype_owners"], device)
    model.features.load_state_dict(state["features"])
    with torch.no_grad():
        model.prototype_vectors.copy_(state["prototype_vectors"].to(device))
    model.last_layer.load_state_dict(state["last_layer"])
    return model


def set_training_stage(model, mode):
    """Apply the upstream LEXNet warm/joint/last-layer parameter policy.

    Keep the complete model in training mode in all three phases. In
    particular, the frozen backbone BatchNorm running statistics continue to
    update, as they do in the upstream train_or_test() path.
    """
    if mode not in {"warm", "joint", "head"}:
        raise ValueError(f"Unknown LEXNet training stage: {mode}")
    model.train()
    for parameter in model.features.parameters():
        parameter.requires_grad_(mode == "joint")
    model.prototype_vectors.requires_grad_(mode in {"warm", "joint"})
    for parameter in model.last_layer.parameters():
        parameter.requires_grad_(mode == "head")


def make_optimizers(model, args):
    """Create the three independent Adam optimizers used by upstream LEXNet."""
    warm_optimizer = torch.optim.Adam(
        [{"params": [model.prototype_vectors],
          "lr": float(args.source_proto_lr)}]
    )
    joint_optimizer = torch.optim.Adam(
        [
            {
                "params": model.features.parameters(),
                "lr": float(args.source_lr),
                "weight_decay": 1e-3,
            },
            {
                "params": [model.prototype_vectors],
                "lr": float(args.source_proto_lr),
            },
        ]
    )
    head_optimizer = torch.optim.Adam(
        [
            {
                "params": model.last_layer.parameters(),
                "lr": float(args.source_head_lr),
            }
        ]
    )
    joint_scheduler = torch.optim.lr_scheduler.StepLR(
        joint_optimizer,
        step_size=int(args.joint_lr_step_size),
        gamma=float(args.gamma_lr),
    )
    return warm_optimizer, joint_optimizer, head_optimizer, joint_scheduler


def train_epoch(model, loader, optimizer, device, loss_fn):
    """Run one complete shuffled pass over the supervised Train partition."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    for features, labels in loader:
        features = features.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, features, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.shape[0])
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size
    if total_examples == 0:
        raise RuntimeError("LEXNet received an empty training loader")
    return total_loss / total_examples


def main():
    args = parse_args()
    if not 16 <= args.seqlen <= 1024:
        raise ValueError("--seqlen must be between 16 and 1024 packets")
    if args.packet_limit is None:
        args.packet_limit = args.seqlen
    if not args.seqlen <= args.packet_limit <= 1024:
        raise ValueError("--packet-limit must be between --seqlen and 1024")
    if not 16 <= args.drop_seq_len <= args.seqlen:
        raise ValueError("--min-flow-packets must be between 16 and --seqlen")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    if min(args.epochs, args.batch_size, args.warm_epochs, args.val_every,
           args.joint_lr_step_size, args.log_every) < 1:
        raise ValueError(
            "epochs, batch-size, warm-epochs, val-every, "
            "joint-lr-step-size and log-every must be positive"
        )
    if args.push_freq < 0 or args.push_start < 0 or args.push_last_epochs < 0:
        raise ValueError("push-freq, push-start and push-last-epochs must be >= 0")
    if args.max_prototypes < 0 or args.prototypes < 1:
        raise ValueError("prototypes must be positive and max-prototypes >= 0")
    if args.source_lr <= 0 or args.source_proto_lr <= 0 or args.source_head_lr <= 0:
        raise ValueError("All LEXNet learning rates must be positive")
    if args.joint_lr_step_size < 1 or not 0.0 < args.gamma_lr <= 1.0:
        raise ValueError("Invalid StepLR configuration")
    if args.val_patience < 0:
        raise ValueError("val-patience must be >= 0")
    if not 0.0 < args.val_fraction < args.train_fraction < 1.0:
        raise ValueError("Require 0 < val-fraction < train-fraction < 1")

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    hypertor_root = str(Path(args.hypertor_root).resolve())
    lexnet_root = str(Path(args.lexnet_root).resolve())
    lexnet_adapter_root = str(Path(args.lexnet_adapter_root).resolve())
    # The adapter is loaded from this checkout, while its `utils` imports come
    # from the original LEXNet source tree when that tree is external.
    sys.path.insert(0, lexnet_root)
    sys.path.insert(0, hypertor_root)
    adapter_file = Path(lexnet_adapter_root) / "lexnet_tor.py"
    spec = importlib.util.spec_from_file_location("lexnet_tor", adapter_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load LEXNet adapter: {adapter_file}")
    lx = importlib.util.module_from_spec(spec)
    sys.modules["lexnet_tor"] = lx
    spec.loader.exec_module(lx)
    lx.configure_sequence_length(args.seqlen)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")

    # Required only by the shared raw-pool loader. This is not a few-shot run:
    # these values merely reserve a small non-empty outer Test split.
    args.k_shot = 1
    args.q_query = 1
    args.adaptive_query = True
    args.aug_variants = 0
    args.aug_seed = 2000
    args.nagle = False
    args.shift = False
    args.loss = False

    print(
        f"[LEXNet] loading signed-size flow pool: "
        f"backend={args.pcap_backend} flow_mode={lx.pc.FLOW_MODE}",
        flush=True,
    )
    all_data = lx.load_pool(args, augment=False)
    labels = lx.parse_labels(args.labels, all_data)
    all_data = {label: all_data[label] for label in labels}

    outer_train, test_data, split_summary = lx.split_pool(
        all_data, args.train_fraction, args.split_seed, min_test_flows=2
    )
    val_share_of_train = args.val_fraction / args.train_fraction
    train_data, val_data = {}, {}
    for label in labels:
        base, views = outer_train[label]
        tr_idx, va_idx = train_valid_indices(
            len(base), label, args.split_seed, val_share_of_train
        )
        empty_views = np.empty((len(va_idx), 0, lx.T), dtype=np.float32)
        train_data[label] = (base[tr_idx], views[tr_idx])
        val_data[label] = (base[va_idx], empty_views)

    # Fit the official two MinMax scalers on Train only. The official loader
    # fits on its supplied Train partition; this flow-disjoint adaptation
    # further excludes Validation and Test from scaler fitting.
    scalers = lx.fit_scalers(train_data, labels)
    train_data = lx.normalized_pool(train_data, scalers)
    val_data = lx.normalized_pool(val_data, scalers)
    test_data = lx.normalized_pool(test_data, scalers)

    train_b, _, train_y = lx.source_arrays(train_data, labels)
    n = len(labels)
    initial_owners = [i for i in range(n) for _ in range(args.prototypes)]
    model = lx.build_model(n, initial_owners, device)
    warm_optimizer, joint_optimizer, head_optimizer, joint_scheduler = (
        make_optimizers(model, args)
    )

    train_dataset = TensorDataset(
        torch.as_tensor(train_b, dtype=torch.float32),
        torch.as_tensor(train_y, dtype=torch.long),
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
        drop_last=False,
    )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_state = None
    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_epoch = 0
    best_phase = ""
    bad_validation_events = 0
    segment_epoch = 0
    stop_reason = "max_epochs"
    cap = args.max_prototypes or None
    start_time = time.perf_counter()

    print(
        f"[LEXNet] classes={labels} train={len(train_y)} "
        f"val={sum(len(val_data[c][0]) for c in labels)} "
        f"test={sum(len(test_data[c][0]) for c in labels)}",
        flush=True,
    )
    print(
        "[LEXNet UPSTREAM SCHEDULE] "
        f"epochs={args.epochs} warm_epochs={args.warm_epochs} "
        f"batch_size={args.batch_size} push_start={args.push_start} "
        f"push_freq={args.push_freq} push_last_epochs={args.push_last_epochs} "
        f"joint_step_size={args.joint_lr_step_size} gamma={args.gamma_lr}",
        flush=True,
    )

    def validate_and_checkpoint(epoch, phase, train_loss=None):
        nonlocal best_state, best_val_acc, best_val_f1, best_epoch, best_phase
        train_metrics = evaluate_split(
            lx, model, train_data, labels, device, args.batch_size
        )
        val_metrics = evaluate_split(
            lx, model, val_data, labels, device, args.batch_size
        )
        if not all(
            math.isfinite(val_metrics[key])
            for key in ("accuracy", "weighted_f1", "loss")
        ):
            raise RuntimeError(
                f"Non-finite validation metrics at epoch={epoch} phase={phase}"
            )
        row = {
            "epoch": int(epoch),
            "phase": phase,
            "train_accuracy": train_metrics["accuracy"],
            "train_loss": (
                float(train_loss) if train_loss is not None
                else train_metrics["loss"]
            ),
            "val_accuracy": val_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_weighted_f1": val_metrics["weighted_f1"],
        }
        history.append(row)
        print(
            f"[LEXNet] validation epoch={epoch} phase={phase} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['weighted_f1']:.4f}",
            flush=True,
        )
        improved = val_metrics["accuracy"] > best_val_acc or (
            val_metrics["accuracy"] == best_val_acc
            and val_metrics["weighted_f1"] > best_val_f1
        )
        if improved:
            best_state = lx.source_snapshot(model, labels)
            best_val_acc = val_metrics["accuracy"]
            best_val_f1 = val_metrics["weighted_f1"]
            best_epoch = int(epoch)
            best_phase = phase
            print(
                f"[LEXNet BEST] epoch={best_epoch} phase={best_phase} "
                f"val_acc={best_val_acc:.4f} val_f1={best_val_f1:.4f}",
                flush=True,
            )
        return improved

    for epoch in range(1, args.epochs + 1):
        segment_epoch += 1
        stage = "warm" if segment_epoch < args.warm_epochs else "joint"
        set_training_stage(model, stage)
        optimizer = warm_optimizer if stage == "warm" else joint_optimizer
        train_loss = train_epoch(model, train_loader, optimizer, device, lx.loss_fn)
        if stage == "joint":
            # The upstream StepLR is stepped once per full Joint epoch.
            joint_scheduler.step()

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"[LEXNet] epoch={epoch}/{args.epochs} "
                f"segment_epoch={segment_epoch} stage={stage} "
                f"loss={train_loss:.6f} prototypes={len(lx.proto_owners(model))}",
                flush=True,
            )

        main_validation_improved = False
        if epoch % args.val_every == 0 or epoch == args.epochs:
            main_validation_improved = validate_and_checkpoint(
                epoch, stage, train_loss
            )
            if main_validation_improved:
                bad_validation_events = 0
            else:
                bad_validation_events += 1

        if (
            args.push_freq
            and epoch >= args.push_start
            and epoch % args.push_freq == 0
        ):
            model, changed = lx.push(
                model,
                torch.as_tensor(train_b),
                torch.as_tensor(train_y),
                device,
                args.batch_size,
                grow=args.grow_source,
                cap=cap,
                epoch_number=epoch,
            )
            if changed:
                # Upstream LEXNet rebuilds/reinitializes the model after a
                # prototype-growth event and resumes with the enlarged owner
                # map. Preserve that behavior rather than silently carrying
                # the old backbone/head into the new architecture.
                owners = lx.proto_owners(model)
                print(
                    f"[LEXNet] prototype growth at epoch={epoch}; "
                    f"reinitializing model with {len(owners)} prototypes",
                    flush=True,
                )
                model = lx.build_model(n, owners, device)
                warm_optimizer, joint_optimizer, head_optimizer, joint_scheduler = (
                    make_optimizers(model, args)
                )
                segment_epoch = 0
            elif args.push_last_epochs and (
                model.prototype_activation_function != "linear"
            ):
                # Official Push phase: freeze backbone/prototypes and train
                # only the last layer for complete passes over Train.
                for head_epoch in range(1, args.push_last_epochs + 1):
                    set_training_stage(model, "head")
                    head_loss = train_epoch(
                        model, train_loader, head_optimizer, device, lx.loss_fn
                    )
                    if validate_and_checkpoint(
                        epoch, f"push-head-{head_epoch}", head_loss
                    ):
                        bad_validation_events = 0

        # Early stopping is an optional supervised-protocol extension. By
        # default it is disabled, so the official full epoch schedule runs.
        # Do not stop before the official prototype-growth window has ended.
        if args.grow_source and args.push_freq:
            first_growth_push = (
                (max(1, args.push_start) + args.push_freq - 1)
                // args.push_freq
            ) * args.push_freq
            last_growth_push = (99 // args.push_freq) * args.push_freq
            growth_phase_end = (
                min(args.epochs, last_growth_push)
                if first_growth_push <= last_growth_push
                else 0
            )
        else:
            growth_phase_end = 0
        if (
            args.val_patience
            and epoch >= max(growth_phase_end, best_epoch)
            and bad_validation_events >= args.val_patience
            and epoch < args.epochs
        ):
            stop_reason = "validation_patience"
            print(
                f"[LEXNet] early stopping at epoch={epoch} "
                f"no improvement in {bad_validation_events} validation events",
                flush=True,
            )
            break

    if best_state is None:
        raise RuntimeError("No valid validation checkpoint; refusing to evaluate Test")

    model = restore_model(lx, n, best_state, device)
    train_metrics = evaluate_split(
        lx, model, train_data, labels, device, args.batch_size
    )
    val_metrics = evaluate_split(lx, model, val_data, labels, device, args.batch_size)
    test_metrics = evaluate_split(lx, model, test_data, labels, device, args.batch_size)
    elapsed = time.perf_counter() - start_time

    torch.save(
        {
            "model": model.state_dict(),
            "prototype_owners": best_state["prototype_owners"],
            "global_labels": labels,
            "scalers": scalers,
            "best_epoch": best_epoch,
            "best_phase": best_phase,
            "seed": args.seed,
        },
        output_dir / "checkpoint-best.pth",
    )
    history_fields = [
        "epoch", "phase", "train_accuracy", "train_loss",
        "val_accuracy", "val_loss", "val_weighted_f1",
    ]
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(history)

    result = {
        "method": "LEXNet-native-supervised",
        "few_shot": False,
        "dataset": args.dataset,
        "pcap_backend": args.pcap_backend,
        "pcap_flow_mode": lx.pc.FLOW_MODE,
        "seqlen": int(args.seqlen),
        "packet_limit": int(args.packet_limit),
        "min_flow_packets": int(args.drop_seq_len),
        "protocol_policy": "tcp-only" if not args.include_udp else "tcp-udp-icmp",
        "sequence_source": (
            "darkflow_native_flow" if args.pcap_backend == "darkflow"
            else "python_flow_partition"
        ),
        "global_labels": labels,
        "local_label_map": {str(g): i for i, g in enumerate(labels)},
        "best_epoch": int(best_epoch),
        "best_phase": best_phase,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "split": {
            "train_fraction_outer": args.train_fraction,
            "validation_fraction_total": args.val_fraction,
            "test_fraction_outer": 1.0 - args.train_fraction,
            "split_seed": args.split_seed,
            "per_class_outer_split": split_summary,
            "train_counts": {str(c): len(train_data[c][0]) for c in labels},
            "validation_counts": {str(c): len(val_data[c][0]) for c in labels},
            "test_counts": {str(c): len(test_data[c][0]) for c in labels},
        },
        "training": {
            "epochs_completed": int(epoch),
            "stop_reason": stop_reason,
            "epochs": int(args.epochs),
            "warm_epochs": int(args.warm_epochs),
            "push_start": int(args.push_start),
            "push_freq": int(args.push_freq),
            "push_last_epochs": int(args.push_last_epochs),
            "batch_size": int(args.batch_size),
            "validation_every_epochs": int(args.val_every),
            "validation_patience": int(args.val_patience),
            "elapsed_seconds": elapsed,
            "seed": args.seed,
            "prototypes": int(len(best_state["prototype_owners"])),
            "source_prototype_owners": best_state["prototype_owners"],
        },
    }
    atomic_json(output_dir / "results.json", result)
    atomic_json(output_dir / "train_eval_stats.json", train_metrics)
    atomic_json(output_dir / "val_eval_stats.json", val_metrics)
    atomic_json(output_dir / "test_eval_stats.json", test_metrics)
    print(
        "[LEXNet RESULT] "
        f"train_acc={train_metrics['accuracy']:.4f} "
        f"val_acc={val_metrics['accuracy']:.4f} "
        f"test_acc={test_metrics['accuracy']:.4f} "
        f"test_f1={test_metrics['weighted_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
