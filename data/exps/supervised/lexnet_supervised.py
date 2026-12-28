#!/usr/bin/env python3
"""Standard supervised LEXNet training on HyperTor's DarkFlow flow cache.

The model, objective, optimizers and push schedule follow the upstream LEXNet
implementation. PCAP extraction is delegated to lexnet_tor.load_pool, which
uses DarkFlow's native RustiFlow-derived FlowReader and keeps train/val/test
splits disjoint at the original-flow level.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[3]
LEXNET_DIR = Path(__file__).resolve().parents[1] / "LEXNet"
for _path in (str(ROOT), str(LEXNET_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import lexnet_tor as lx  # noqa: E402


DATASET_PCAP_PATHS = {
    "cicdarknet": "ISCX-Tor-NonTor-2017/Tor",
    "tcub": "darknet-dataset-2020/tor",
    "safesurf2025": "SafeSurf-Darknet-2025/Tor",
    "sc": "SC/TOR",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexnet-root", default=str(LEXNET_DIR))
    parser.add_argument("--lexnet-adapter-root", default=str(LEXNET_DIR))
    parser.add_argument("--hypertor-root", default=str(ROOT))
    parser.add_argument("--dataset", choices=tuple(DATASET_PCAP_PATHS), default="cicdarknet")
    parser.add_argument("--labels", "--class-labels", "--train-labels", dest="labels", default="")
    parser.add_argument("--data-pcap-dir", default="")
    parser.add_argument("--cache-dir", default=str(ROOT / "data"))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--label-map", default="")
    parser.add_argument("--pcap-backend", choices=("darkflow",), default="darkflow")
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-udp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--samples-per-label", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=2026)
    parser.add_argument(
        "--min-flow-packets",
        "--drop-seq-len",
        dest="drop_seq_len",
        type=int,
        default=int(os.environ.get("MIN_FLOW_PACKETS", "16")),
    )
    parser.add_argument("--seqlen", "--seq-len", dest="seqlen", type=int, default=20)
    parser.add_argument("--packet-limit", type=int, default=None)
    # These defaults match the RustiFlow/DarkFlow flow-reader CLI configuration.
    parser.add_argument("--idle-timeout", type=float, default=120.0)
    parser.add_argument("--active-timeout", type=int, default=3600)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--warm-epochs", type=int, default=5)
    parser.add_argument("--push-freq", type=int, default=20)
    parser.add_argument("--push-start", type=int, default=10)
    parser.add_argument("--push-last-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--batch-log-every", type=int, default=1)
    parser.add_argument("--source-lr", type=float, default=1e-3)
    parser.add_argument("--source-proto-lr", type=float, default=1e-1)
    parser.add_argument("--source-head-lr", type=float, default=1e-2)
    parser.add_argument("--joint-lr-step-size", type=int, default=100)
    parser.add_argument("--gamma-lr", type=float, default=0.5)
    parser.add_argument("--prototypes", type=int, default=1)
    parser.add_argument("--max-prototypes", type=int, default=0)
    parser.add_argument("--grow-prototypes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--val-patience", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    # Internal arguments required by the shared LEXNet PCAP-pool loader.
    parser.add_argument("--k-shot", type=int, default=1)
    parser.add_argument("--q-query", type=int, default=1)
    parser.add_argument("--adaptive-query", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aug-variants", type=int, default=2)
    parser.add_argument("--aug-seed", type=int, default=2000)
    parser.add_argument("--nagle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shift", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--loss", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args(argv)


def make_optimizers(model, args):
    """Construct the three independent optimizers from upstream LEXNet."""
    return lx.source_optimizers(model, args)


def set_training_stage(model, stage):
    """Set warm/joint/head trainability without freezing BatchNorm statistics."""
    return lx.stage(model, stage)


def _forward_logits(model, inputs):
    try:
        output = model(inputs)
    except NotImplementedError:
        output = model.last_layer(model.features(inputs))
    return output[0] if isinstance(output, (tuple, list)) else output


def _restore_modes(model, modes):
    for module, training in modes:
        module.training = training


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    loss_fn,
    *,
    epoch=None,
    phase="train",
    batch_log_every=1,
):
    """Run one train epoch and print per-batch input/output diagnostics."""
    if batch_log_every < 0:
        raise ValueError("batch_log_every must be nonnegative")
    lx.configure_batch_logging(1)
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    total_batches = len(loader)

    for batch_index, (inputs, targets) in enumerate(loader, 1):
        inputs = inputs.to(device=device, dtype=torch.float32)
        targets = targets.to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)

        logits = distances = None
        if loss_fn is lx.loss_fn:
            logits, distances = model(inputs)
            loss = loss_fn(model, inputs, targets, outputs=(logits, distances))
        else:
            loss = loss_fn(model, inputs, targets)

        if not torch.is_tensor(loss) or loss.ndim != 0:
            raise TypeError("LEXNet loss_fn must return a scalar torch.Tensor")
        loss.backward()
        optimizer.step()

        should_log = batch_log_every > 0 and (batch_index - 1) % batch_log_every == 0
        if logits is None:
            modes = [(module, module.training) for module in model.modules()]
            model.eval()
            with torch.no_grad():
                logits = _forward_logits(model, inputs)
            _restore_modes(model, modes)
        if should_log:
            lx.log_batch_io(
                f"supervised train epoch={epoch if epoch is not None else '?'} "
                f"phase={phase} batch={batch_index}/{total_batches}",
                inputs,
                targets,
                logits,
                loss,
                distances,
            )

        batch_size = len(targets)
        total_loss += float(loss.detach()) * batch_size
        total_correct += int((logits.detach().argmax(1) == targets).sum()) if logits is not None else 0
        total_samples += batch_size

    if not total_samples:
        raise ValueError("LEXNet training loader is empty")
    return {
        "loss": total_loss / total_samples,
        "accuracy_pct": 100.0 * total_correct / total_samples,
        "samples": total_samples,
    }


def evaluate_epoch(model, loader, device, *, split, batch_log_every=1):
    """Evaluate a clean held-out split; never update BatchNorm statistics."""
    if batch_log_every < 0:
        raise ValueError("batch_log_every must be nonnegative")
    lx.configure_batch_logging(1)
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    targets_all, predictions_all = [], []
    total_batches = len(loader)
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(loader, 1):
            inputs = inputs.to(device=device, dtype=torch.float32)
            targets = targets.to(device=device, dtype=torch.long)
            logits, distances = model(inputs)
            loss = lx.loss_fn(model, inputs, targets, outputs=(logits, distances))
            predictions = logits.argmax(1)
            if batch_log_every > 0 and (batch_index - 1) % batch_log_every == 0:
                lx.log_batch_io(
                    f"supervised {split} batch={batch_index}/{total_batches}",
                    inputs,
                    targets,
                    logits,
                    loss,
                    distances,
                )
            batch_size = len(targets)
            total_loss += float(loss) * batch_size
            total_correct += int((predictions == targets).sum())
            total_samples += batch_size
            targets_all.extend(targets.cpu().tolist())
            predictions_all.extend(predictions.cpu().tolist())

    if not total_samples:
        return {
            "loss": None,
            "accuracy_pct": None,
            "samples": 0,
            "targets": [],
            "predictions": [],
        }
    return {
        "loss": total_loss / total_samples,
        "accuracy_pct": 100.0 * total_correct / total_samples,
        "samples": total_samples,
        "targets": targets_all,
        "predictions": predictions_all,
    }


def _loader(x, y, batch_size, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(x, dtype=np.float32)),
        torch.from_numpy(np.asarray(y, dtype=np.int64)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _split_raw_pool(args):
    """Make disjoint Fit/Validation/Test splits before fitting scalers."""
    pool = lx.load_pool(args, augment=False)
    labels = lx.parse_labels(args.labels, pool)
    train_pool, test_pool, split_summary = lx.split_pool(
        {label: pool[label] for label in labels},
        args.train_fraction,
        args.split_seed,
        min_test_flows=1,
    )
    fit_pool, val_pool = {}, {}
    for label in labels:
        base, views = train_pool[label]
        fit_indices, val_indices = lx.validation_indices(
            len(base), label, args.val_fraction, args.split_seed, required=1, fit_required=1
        )
        fit_pool[label] = (base[fit_indices], views[fit_indices])
        val_pool[label] = (
            base[val_indices],
            np.empty((len(val_indices), 0, lx.T), dtype=np.float32),
        )
        split_summary[str(label)].update(
            fit_flows=int(len(fit_indices)),
            validation_flows=int(len(val_indices)),
        )
    return labels, fit_pool, val_pool, test_pool, split_summary


def _classification_metrics(evaluation, labels):
    y_true = np.asarray(evaluation["targets"], dtype=np.int64)
    y_pred = np.asarray(evaluation["predictions"], dtype=np.int64)
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth), int(prediction)] += 1
    per_class = {}
    for index, global_label in enumerate(labels):
        support = int(matrix[index].sum())
        per_class[int(global_label)] = {
            "support": support,
            "accuracy_pct": (
                100.0 * float(matrix[index, index]) / support if support else None
            ),
        }
    return {"confusion_matrix": matrix.tolist(), "per_class": per_class}


def _scaler_metadata(scalers):
    size, direction = scalers
    return {
        "absolute_size": {
            "data_min": size.data_min_.tolist(),
            "data_max": size.data_max_.tolist(),
            "scale": size.scale_.tolist(),
            "min": size.min_.tolist(),
        },
        "direction": {
            "data_min": direction.data_min_.tolist(),
            "data_max": direction.data_max_.tolist(),
            "scale": direction.scale_.tolist(),
            "min": direction.min_.tolist(),
        },
    }


def _save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def run(args):
    if not args.data_pcap_dir:
        relative = DATASET_PCAP_PATHS[args.dataset]
        args.data_pcap_dir = str(Path(args.hypertor_root) / "data" / "_traces" / "_raw" / relative)
    if not args.output_dir:
        raise ValueError("--output-dir is required")
    if not 0.0 < args.train_fraction < 1.0 or not 0.0 <= args.val_fraction < 1.0:
        raise ValueError("train_fraction must be in (0,1) and val_fraction in [0,1)")
    if args.epochs < 1 or args.batch_size < 1 or args.val_every < 1:
        raise ValueError("epochs, batch_size and val_every must be positive")
    if args.push_freq < 1 or args.push_start < 1 or args.push_last_epochs < 0:
        raise ValueError("push_freq/push_start must be positive and push_last_epochs nonnegative")
    if args.warm_epochs < 0 or args.joint_lr_step_size < 1:
        raise ValueError("warm_epochs must be nonnegative and joint_lr_step_size positive")
    if args.val_patience < 0 or args.log_every < 1 or args.prototypes < 1:
        raise ValueError("val_patience must be nonnegative; log_every/prototypes positive")
    if args.max_prototypes < 0 or args.samples_per_label < 0:
        raise ValueError("max_prototypes and samples_per_label must be nonnegative")
    if args.packet_limit is None:
        args.packet_limit = args.seqlen
    if not args.seqlen <= args.packet_limit <= lx.MAX_SEQLEN:
        raise ValueError("packet_limit must be between seqlen and 1024")
    if not lx.MIN_SEQLEN <= args.drop_seq_len <= args.seqlen:
        raise ValueError("min-flow-packets must be between 16 and seqlen")
    if args.batch_log_every < 0:
        raise ValueError("batch-log-every must be nonnegative")

    lx.configure_sequence_length(args.seqlen)
    lx.configure_batch_logging(args.batch_log_every)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")

    labels, fit_raw, val_raw, test_raw, split_summary = _split_raw_pool(args)
    scalers = lx.fit_scalers(fit_raw, labels)
    fit_data = lx.normalized_pool(fit_raw, scalers)
    val_data = lx.normalized_pool(val_raw, scalers)
    test_data = lx.normalized_pool(test_raw, scalers)
    x_train, _, y_train = lx.source_arrays(fit_data, labels)
    x_val, _, y_val = lx.source_arrays(val_data, labels)
    x_test, _, y_test = lx.source_arrays(test_data, labels)

    def label_hist(values):
        unique, counts = np.unique(np.asarray(values, dtype=np.int64), return_counts=True)
        return {str(int(label)): int(count) for label, count in zip(unique, counts)}

    print(
        "[LEXNet supervised split] "
        + json.dumps(
            {
                "flows_per_class": split_summary,
                "train_label_hist": label_hist(y_train),
                "validation_label_hist": label_hist(y_val),
                "test_label_hist": label_hist(y_test),
                "train_shape": list(x_train.shape),
                "validation_shape": list(x_val.shape),
                "test_shape": list(x_test.shape),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    train_loader = _loader(x_train, y_train, args.batch_size, shuffle=True)
    val_loader = _loader(x_val, y_val, args.batch_size, shuffle=False) if len(x_val) else None
    test_loader = _loader(x_test, y_test, args.batch_size, shuffle=False)
    if args.prepare_only:
        print(
            f"[LEXNet supervised data] labels={labels} train={len(x_train)} "
            f"val={len(x_val)} test={len(x_test)}",
            flush=True,
        )
        return None

    n_classes = len(labels)
    owners = [class_id for class_id in range(n_classes) for _ in range(args.prototypes)]
    model = lx.build_model(n_classes, owners, device)
    warm_optimizer, joint_optimizer, head_optimizer, scheduler = make_optimizers(model, args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    best_state, best_epoch, best_val = None, None, -float("inf")
    bad_validations = 0
    segment_epoch = 0
    history = []
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        segment_epoch += 1
        phase = "warm" if segment_epoch < args.warm_epochs else "joint"
        set_training_stage(model, phase)
        optimizer = warm_optimizer if phase == "warm" else joint_optimizer
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            lx.loss_fn,
            epoch=epoch,
            phase=phase,
            batch_log_every=args.batch_log_every,
        )
        if phase == "joint":
            scheduler.step()

        pushed = False
        grew = False
        if epoch >= args.push_start and epoch < args.epochs and epoch % args.push_freq == 0:
            model, grew = lx.push(
                model,
                torch.from_numpy(x_train),
                torch.from_numpy(y_train),
                device,
                args.batch_size,
                grow=args.grow_prototypes,
                cap=args.max_prototypes or None,
                epoch_number=epoch,
            )
            pushed = True
            if grew:
                owners = lx.proto_owners(model)
                model = lx.build_model(n_classes, owners, device)
                warm_optimizer, joint_optimizer, head_optimizer, scheduler = make_optimizers(model, args)
                segment_epoch = 0
            elif args.push_last_epochs:
                set_training_stage(model, "head")
                for head_epoch in range(1, args.push_last_epochs + 1):
                    train_epoch(
                        model,
                        train_loader,
                        head_optimizer,
                        device,
                        lx.loss_fn,
                        epoch=epoch,
                        phase=f"push-head-{head_epoch}",
                        batch_log_every=args.batch_log_every,
                    )

        val_metrics = None
        if val_loader is not None and (
            epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs or pushed
        ):
            val_metrics = evaluate_epoch(
                model, val_loader, device, split="validation",
                batch_log_every=args.batch_log_every,
            )
            score = float(val_metrics["accuracy_pct"])
            if score > best_val:
                best_val, best_epoch, bad_validations = score, epoch, 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                bad_validations += 1
            if args.val_patience and bad_validations >= args.val_patience:
                history.append({
                    "epoch": epoch,
                    "phase": phase,
                    "train": train_metrics,
                    "validation": {
                        key: value for key, value in val_metrics.items()
                        if key not in {"targets", "predictions"}
                    },
                    "pushed": pushed,
                    "grew": grew,
                })
                print(f"[LEXNet supervised] early stop at epoch={epoch}", flush=True)
                break

        history.append({
            "epoch": epoch,
            "phase": phase,
            "train": train_metrics,
            "validation": (
                {
                    key: value for key, value in val_metrics.items()
                    if key not in {"targets", "predictions"}
                }
                if val_metrics is not None else None
            ),
            "pushed": pushed,
            "grew": grew,
            "prototypes": len(lx.proto_owners(model)),
        })
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            val_text = "n/a" if val_metrics is None else f"{val_metrics['accuracy_pct']:.2f}%"
            print(
                f"[LEXNet supervised] epoch={epoch}/{args.epochs} phase={phase} "
                f"train_loss={train_metrics['loss']:.5f} "
                f"train_acc={train_metrics['accuracy_pct']:.2f}% "
                f"val_acc={val_text} prototypes={len(lx.proto_owners(model))}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate_epoch(
        model, test_loader, device, split="test", batch_log_every=args.batch_log_every
    )
    test_metrics.update(_classification_metrics(test_metrics, labels))
    test_metrics.pop("targets", None)
    test_metrics.pop("predictions", None)
    elapsed = time.perf_counter() - start_time

    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "labels": [int(label) for label in labels],
            "prototype_owners": [int(owner) for owner in lx.proto_owners(model)],
            "scalers": _scaler_metadata(scalers),
            "config": vars(args),
        },
        output_dir / "best_model.pt",
    )
    results = {
        "method": "LEXNet",
        "training_mode": "standard_supervised",
        "dataset": args.dataset,
        "labels": [int(label) for label in labels],
        "n_classes": n_classes,
        "input_features": list(lx.LEXNET_SOURCE_FEATURES),
        "input_representation": "absolute_packet_size_plus_direction",
        "pcap_backend": "darkflow",
        "pcap_flow_mode": "darkflow",
        "idle_timeout": args.idle_timeout,
        "active_timeout": args.active_timeout,
        "expiration_check_interval": lx.pc.DARKFLOW_EXPIRATION_CHECK_INTERVAL,
        "split": split_summary,
        "train_samples": int(len(x_train)),
        "validation_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "best_epoch": best_epoch,
        "best_validation_accuracy_pct": best_val if best_state is not None else None,
        "test": test_metrics,
        "training_seconds": elapsed,
        "history": history,
        "config": vars(args),
    }
    _save_json(output_dir / "results.json", results)
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_validation_accuracy_pct": results["best_validation_accuracy_pct"],
                "test_accuracy_pct": test_metrics["accuracy_pct"],
                "test_loss": test_metrics["loss"],
                "training_seconds": elapsed,
            },
            indent=2,
        ),
        flush=True,
    )
    return results


def main(argv=None):
    args = parse_args(argv)
    # Keep the model implementation and adapter import roots explicit.
    for path in (args.hypertor_root, args.lexnet_adapter_root, args.lexnet_root):
        if path and str(Path(path).expanduser().resolve()) not in sys.path:
            sys.path.insert(0, str(Path(path).expanduser().resolve()))
    return run(args)


if __name__ == "__main__":
    main()
