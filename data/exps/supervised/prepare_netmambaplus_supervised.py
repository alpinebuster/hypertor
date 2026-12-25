"""Prepare native NetMamba+ byte/size/IAT JSON splits (no few-shot)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from supervised_common import atomic_json, parse_label_spec, train_valid_indices


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--netmambaplus-root", required=True, help="Original NetMamba+ source root"
    )
    p.add_argument(
        "--netmambaplus-adapter-root",
        required=True,
        help="HyperTor adapter directory containing prepare_netmambaplus_tor.py",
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
    p.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-udp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--pcap-backend", "--pcap_backend", choices=("darkflow",),
        default="darkflow", help="DarkFlow PCAP extraction backend",
    )
    p.add_argument(
        "--pcap-fallback-backend",
        choices=("none", "scapy"),
        default="scapy",
        help="Fallback for recognized DarkFlow compatibility/binding failures",
    )
    p.add_argument(
        "--pcap-flow-mode", "--pcap_flow_mode",
        choices=("darkflow", "cicflowmeter", "legacy"), default="darkflow",
        help="Use native DarkFlow flow extraction by default",
    )
    p.add_argument("--fingerprint", choices=("stat", "sha256"), default="stat")
    p.add_argument("--idle-timeout", type=float, default=240.0)
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument("--min-flow-packets", type=int, default=5)
    p.add_argument("--samples-per-label", type=int, default=0)
    p.add_argument("--pcap-sampling-seed", type=int, default=2026)
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument(
        "--size-key", choices=("sizes", "signed_sizes"), default="signed_sizes"
    )
    p.add_argument(
        "--debias",
        choices=("zero_ip_port", "local-zero-ip-port", "none"),
        default="local-zero-ip-port",
    )
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return p.parse_args()


def format_float_sequence(values):
    return " ".join(format(float(x), ".8g") for x in np.asarray(values).reshape(-1))


def inverse_iat_transform(values):
    """Undo prepare_netmambaplus_tor.native_sequence before the official loader.

    The NPZ cache stores sigmoid(log(1 + IAT)) values, while the upstream JSON
    loader expects raw IATs and applies that transform itself.
    """
    encoded = np.asarray(values, dtype=np.float64).reshape(-1)
    raw = np.full(encoded.shape, np.inf, dtype=np.float64)
    valid = encoded < (1.0 - 1e-7)
    raw[valid] = (2.0 * encoded[valid] - 1.0) / (1.0 - encoded[valid])
    raw[valid] = np.maximum(raw[valid], 0.0)
    return raw


def make_json_row(
    bytes_row, sizes_row, intervals_row, local_label, class_name, size_key, mtu
):
    raw = np.asarray(bytes_row, dtype=np.uint8)
    if raw.shape != (1600,):
        raise ValueError(f"Expected 1600 native bytes, got {raw.shape}")
    packets = raw.reshape(5, 320)
    byte_strings = [" ".join(str(int(x)) for x in packet) for packet in packets]

    # The NPZ cache stores already shifted/clipped model inputs. The native
    # fine-tune JSON loader applies the shift/clipping itself, so invert that
    # preprocessing here to avoid a second +MTU / sigmoid(log(1+IAT)).
    encoded_sizes = np.asarray(sizes_row, dtype=np.float64).reshape(-1)
    raw_sizes = (
        encoded_sizes - float(mtu) if size_key == "signed_sizes" else encoded_sizes
    )
    raw_intervals = inverse_iat_transform(intervals_row)
    seq_key = "signed_sizes" if size_key == "signed_sizes" else "sizes"
    return {
        "data": byte_strings,
        seq_key: format_float_sequence(raw_sizes),
        "intervals": format_float_sequence(raw_intervals),
        "label": int(local_label),
        "name": str(class_name),
    }


def validate_sequence_source(metadata, args):
    """Reject a prepared pool from a different parser or sequence source."""
    expected_sources = (
        {
            "darkflow_native_flow",
            "darkflow_native_flow_with_scapy_fallback",
            "scapy_legacy_fallback",
        }
        if args.pcap_flow_mode == "darkflow"
        else {"legacy_frame_replay"}
    )
    captures = metadata.get("effective_capture_modes")
    invalid_fallback = (
        not isinstance(captures, list)
        or not captures
        or any(
            not isinstance(row, dict)
            or row.get("flow_mode") not in {"darkflow", "legacy"}
            or (
                row.get("flow_mode") == "darkflow"
                and (
                    row.get("parser_backend") != "darkflow"
                    or row.get("fallback_reason") is not None
                )
            )
            or (
                row.get("flow_mode") == "legacy"
                and (
                    row.get("parser_backend") != "scapy"
                    or not row.get("fallback_reason")
                )
            )
            for row in captures
        )
    ) if args.pcap_flow_mode == "darkflow" else False
    expected_source = None
    if args.pcap_flow_mode == "darkflow" and isinstance(captures, list) and captures:
        modes = {row.get("flow_mode") for row in captures if isinstance(row, dict)}
        expected_source = (
            "darkflow_native_flow"
            if modes == {"darkflow"}
            else "scapy_legacy_fallback"
            if modes == {"legacy"}
            else "darkflow_native_flow_with_scapy_fallback"
        )
    if (
        metadata.get("pcap_backend") != args.pcap_backend
        or metadata.get("pcap_flow_mode") != args.pcap_flow_mode
        or metadata.get("pcap_fallback_backend") != args.pcap_fallback_backend
        or metadata.get("sequence_source") not in expected_sources
        or (
            expected_source is not None
            and metadata.get("sequence_source") != expected_source
        )
        or metadata.get("byte_backend") != "scapy"
        or metadata.get("byte_source") != "scapy_packet_decoder"
        or invalid_fallback
    ):
        raise RuntimeError(
            "NetMamba+ prepared cache does not match the requested PCAP "
            f"backend/flow mode/sequence source/byte backend: {args.pcap_backend}/"
            f"{args.pcap_flow_mode}/{sorted(expected_sources)}/scapy"
        )


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.info(
        "[NETMAMBAPLUS SUPERVISED] preparing dataset=%s labels=%s pcap=%s",
        args.dataset,
        args.labels or "all",
        args.data_pcap_dir,
    )
    if not 0.0 < args.val_fraction < args.train_fraction < 1.0:
        raise ValueError("Require 0 < val-fraction < train-fraction < 1")

    root = Path(args.netmambaplus_root).expanduser().resolve()
    adapter_root = Path(args.netmambaplus_adapter_root).expanduser().resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(Path(args.hypertor_root).expanduser().resolve()))
    adapter_file = adapter_root / "prepare_netmambaplus_tor.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_netmambaplus_tor", adapter_file
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load NetMamba+ adapter: {adapter_file}")
    prep = importlib.util.module_from_spec(spec)
    sys.modules["prepare_netmambaplus_tor"] = prep
    spec.loader.exec_module(prep)

    prep_args = SimpleNamespace(
        netmamba_root=str(root),
        data_pcap_dir=args.data_pcap_dir,
        dataset=args.dataset,
        cache_dir=args.cache_dir,
        output="",
        rebuild_cache=args.rebuild_cache,
        label_map=args.label_map,
        recursive=args.recursive,
        include_udp=args.include_udp,
        pcap_flow_mode=args.pcap_flow_mode,
        pcap_backend=args.pcap_backend,
        pcap_fallback_backend=args.pcap_fallback_backend,
        skip_unknown_labels=False,
        deduplicate=args.deduplicate,
        fingerprint=args.fingerprint,
        flow_mode="bi",
        size_key=args.size_key,
        debias=args.debias,
        idle_timeout=args.idle_timeout,
        packet_limit=args.packet_limit,
        min_flow_packets=args.min_flow_packets,
        samples_per_label=args.samples_per_label,
        pcap_sampling_seed=args.pcap_sampling_seed,
        train_fraction=args.train_fraction,
        k_shot=1,
        q_query=1,
        adaptive_query=True,
        split_seed=args.split_seed,
        aug_variants=0,  # no Support-only or Query augmentation in this baseline
        aug_seed=2000,
        nagle=False,
        packet_shift=False,
        packet_loss=False,
        packet_duplication=False,
        max_rate=0.05,
        max_rtt=0.011,
        mss=1460,
    )

    prep_args.pool = "train"
    logging.info("[NETMAMBAPLUS SUPERVISED] preparing outer Train pool")
    train_cache = prep.prepare(prep_args)
    prep_args.pool = "test"
    logging.info("[NETMAMBAPLUS SUPERVISED] preparing held-out Test pool")
    test_cache = prep.prepare(prep_args)
    logging.info(
        "[NETMAMBAPLUS SUPERVISED] native caches ready: train=%s test=%s",
        train_cache,
        test_cache,
    )

    with np.load(train_cache, allow_pickle=False) as z:
        train_pool = {
            key: z[key].copy()
            for key in ("flow_id", "labels", "bytes", "sizes", "intervals")
        }
        train_meta = json.loads(str(z["metadata"].item()))
    with np.load(test_cache, allow_pickle=False) as z:
        test_pool = {
            key: z[key].copy()
            for key in ("flow_id", "labels", "bytes", "sizes", "intervals")
        }
        test_meta = json.loads(str(z["metadata"].item()))

    validate_sequence_source(train_meta, args)
    validate_sequence_source(test_meta, args)
    if train_meta.get("split_manifest_sha256") != test_meta.get(
        "split_manifest_sha256"
    ):
        raise RuntimeError(
            "NetMamba+ Train/Test caches do not share the same flow split manifest"
        )
    available = sorted(set(int(x) for x in train_pool["labels"]))
    if args.labels:
        labels = parse_label_spec(args.labels, available)
    else:
        labels = available

    val_share = args.val_fraction / args.train_fraction
    train_rows, val_rows, test_rows = [], [], []
    train_ids, val_ids, test_ids = [], [], []
    counts = {"train": {}, "valid": {}, "test": {}}

    for local_id, global_id in enumerate(labels):
        train_idx_all = np.flatnonzero(train_pool["labels"] == global_id)
        test_idx_all = np.flatnonzero(test_pool["labels"] == global_id)
        if len(train_idx_all) < 2 or len(test_idx_all) < 1:
            raise ValueError(
                f"class {global_id} needs >=2 outer-Train and >=1 Test flows; "
                f"got train={len(train_idx_all)}, test={len(test_idx_all)}"
            )
        tr_local, va_local = train_valid_indices(
            len(train_idx_all), global_id, args.split_seed, val_share
        )
        tr_idx = train_idx_all[tr_local]
        va_idx = train_idx_all[va_local]

        def append_rows(indices, pool, target, ids_target):
            for idx in indices:
                target.append(
                    make_json_row(
                        pool["bytes"][idx],
                        pool["sizes"][idx],
                        pool["intervals"][idx],
                        local_id,
                        prep.NAMES[global_id],
                        args.size_key,
                        prep.MTU,
                    )
                )
                ids_target.append(str(pool["flow_id"][idx]))

        append_rows(tr_idx, train_pool, train_rows, train_ids)
        append_rows(va_idx, train_pool, val_rows, val_ids)
        append_rows(test_idx_all, test_pool, test_rows, test_ids)
        counts["train"][str(global_id)] = int(len(tr_idx))
        counts["valid"][str(global_id)] = int(len(va_idx))
        counts["test"][str(global_id)] = int(len(test_idx_all))

    if len(set(train_ids + val_ids + test_ids)) != len(train_ids) + len(val_ids) + len(
        test_ids
    ):
        raise RuntimeError("Flow-ID overlap detected across Train/Validation/Test")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info(
        "[NETMAMBAPLUS SUPERVISED] writing JSON splits: train=%d valid=%d test=%d",
        len(train_rows),
        len(val_rows),
        len(test_rows),
    )
    for filename, rows in (
        ("data-train.json", train_rows),
        ("data-valid.json", val_rows),
        ("data-test.json", test_rows),
    ):
        (output_dir / filename).write_text(
            json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )

    metadata = {
        "method": "NetMambaPlus-native-supervised-finetune",
        "few_shot": False,
        "dataset": args.dataset,
        "pcap_backend": train_meta["pcap_backend"],
        "pcap_flow_mode": train_meta["pcap_flow_mode"],
        "sequence_source": train_meta["sequence_source"],
        "sequence_source_features": train_meta["sequence_source_features"],
        "length_definition": train_meta["length_definition"],
        "dataset_type": "byte_size_interval",
        "model": "fuse3_mamba_classifier",
        "input_features": [
            "native_packet_bytes",
            "signed_packet_size_sequence"
            if args.size_key == "signed_sizes"
            else "packet_size_sequence",
            "packet_inter_arrival_time_sequence",
        ],
        "size_key": args.size_key,
        "sequence_length": 20,
        "byte_length": 1600,
        "global_labels": labels,
        "local_label_map": {str(g): i for i, g in enumerate(labels)},
        "class_names": {str(g): prep.NAMES[g] for g in labels},
        "counts": counts,
        "split": {
            "outer_train_fraction": args.train_fraction,
            "validation_fraction_total": args.val_fraction,
            "test_fraction_outer": 1.0 - args.train_fraction,
            "split_seed": args.split_seed,
            "train_valid_split": "classwise deterministic split of outer Train pool",
            "split_manifest_sha256": train_meta.get("split_manifest_sha256"),
            "train_cache": str(train_cache),
            "test_cache": str(test_cache),
        },
        "flow_id_sha256": {
            "train": __import__("hashlib")
            .sha256("\n".join(train_ids).encode())
            .hexdigest(),
            "valid": __import__("hashlib")
            .sha256("\n".join(val_ids).encode())
            .hexdigest(),
            "test": __import__("hashlib")
            .sha256("\n".join(test_ids).encode())
            .hexdigest(),
        },
        "flow_ids_disjoint": True,
    }
    atomic_json(output_dir / "metadata.json", metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
