"""Prepare native NetMamba 40x40 grayscale ImageFolder splits (no few-shot)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from supervised_common import atomic_json, safe_class_name, train_valid_indices


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--netmamba-root", required=True, help="Original NetMamba source root"
    )
    p.add_argument(
        "--netmamba-adapter-root",
        required=True,
        help="HyperTor adapter directory containing netmamba_byte_tor.py",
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
        "--pcap-flow-mode", "--pcap_flow_mode", choices=("cicflowmeter", "legacy", "darkflow"), default="cicflowmeter"
    )
    p.add_argument(
        "--pcap-backend", "--pcap_backend", choices=("scapy", "darkflow"),
        default="scapy", help="Compatibility flag: NetMamba always uses Scapy",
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
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return p.parse_args()


def save_image_split(
    root: Path,
    split_name: str,
    data_by_class: dict,
    labels: list[int],
    names: tuple[str, ...],
):
    counts = {}
    total_images = sum(len(data_by_class.get(label, ())) for label in labels)
    written_images = 0
    started_at = time.monotonic()
    for local_id, global_id in enumerate(labels):
        name = names[global_id]
        folder = f"{local_id:02d}_{global_id:02d}_{safe_class_name(name)}"
        target = root / split_name / folder
        target.mkdir(parents=True, exist_ok=True)
        values = data_by_class.get(global_id)
        if values is None:
            raise ValueError(f"Missing class {global_id} in {split_name} data")
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != 1600 or values.dtype != np.uint8:
            raise ValueError(
                f"Invalid NetMamba byte rows for class {global_id}: "
                f"shape={values.shape}, dtype={values.dtype}"
            )
        for i, row in enumerate(values):
            Image.fromarray(row.reshape(40, 40), mode="L").save(
                target / f"flow_{i:08d}.png"
            )
            written_images += 1
            if written_images % 100 == 0 or written_images == total_images:
                logging.info(
                    "[NETMAMBA IMAGE SAVE] split=%s images=%d/%d elapsed=%.1fs",
                    split_name,
                    written_images,
                    total_images,
                    time.monotonic() - started_at,
                )
        counts[str(global_id)] = int(len(values))
    return counts


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.info(
        "[NETMAMBA SUPERVISED] preparing dataset=%s labels=%s pcap=%s",
        args.dataset,
        args.labels or "all",
        args.data_pcap_dir,
    )
    if not 0.0 < args.val_fraction < args.train_fraction < 1.0:
        raise ValueError("Require 0 < val-fraction < train-fraction < 1")

    netmamba_root = Path(args.netmamba_root).expanduser().resolve()
    adapter_root = Path(args.netmamba_adapter_root).expanduser().resolve()
    sys.path.insert(0, str(netmamba_root))
    sys.path.insert(0, str(netmamba_root / "src"))
    sys.path.insert(0, str(Path(args.hypertor_root).expanduser().resolve()))
    adapter_file = adapter_root / "netmamba_byte_tor.py"
    spec = importlib.util.spec_from_file_location("netmamba_byte_tor", adapter_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load NetMamba adapter: {adapter_file}")
    nm = importlib.util.module_from_spec(spec)
    sys.modules["netmamba_byte_tor"] = nm
    spec.loader.exec_module(nm)

    nm.setup_upstream(netmamba_root)
    prep_args = SimpleNamespace(
        dataset=args.dataset,
        data_pcap_dir=args.data_pcap_dir,
        input_kind="capture",
        cache_dir=args.cache_dir,
        label_map=args.label_map,
        skip_unknown_labels=False,
        deduplicate=args.deduplicate,
        fingerprint=args.fingerprint,
        recursive=args.recursive,
        include_udp=args.include_udp,
        pcap_flow_mode=args.pcap_flow_mode,
        pcap_backend="scapy",
        packet_limit=args.packet_limit,
        idle_timeout=args.idle_timeout,
        pcap_sampling_seed=args.pcap_sampling_seed,
        min_flow_packets=args.min_flow_packets,
        samples_per_label=args.samples_per_label,
        train_fraction=args.train_fraction,
        split_seed=args.split_seed,
        # Only used by the legacy adapter to enforce a non-empty outer Test pool.
        k_shot=1,
        q_query=1,
        adaptive_query=True,
        rebuild_cache=args.rebuild_cache,
    )

    logging.info("[NETMAMBA SUPERVISED] extracting/reusing native byte cache")
    train_all, test_all, cache_key, split_info = nm.prepare_data(
        prep_args, netmamba_root
    )
    logging.info(
        "[NETMAMBA SUPERVISED] native byte cache ready: train=%d test=%d classes=%d",
        sum(len(rows) for rows in train_all.values()),
        sum(len(rows) for rows in test_all.values()),
        len(train_all),
    )
    split_info = dict(split_info)
    split_info.pop("episode_protocol", None)
    split_info["data_protocol"] = (
        "flow-level class-stratified Train/Validation/Test; no episodes"
    )
    labels = nm.parse_labels(args.labels) if args.labels else sorted(train_all)
    missing = sorted(set(labels) - set(train_all) | (set(labels) - set(test_all)))
    if missing:
        raise ValueError(f"Requested classes missing from NetMamba data: {missing}")

    val_share = args.val_fraction / args.train_fraction
    train_data, val_data = {}, {}
    for label in labels:
        rows = np.asarray(train_all[label])
        tr_idx, va_idx = train_valid_indices(
            len(rows), label, args.split_seed, val_share
        )
        train_data[label] = rows[tr_idx]
        val_data[label] = rows[va_idx]
    test_data = {label: np.asarray(test_all[label]) for label in labels}

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(
        "[NETMAMBA SUPERVISED] writing ImageFolder: train=%d valid=%d test=%d",
        sum(len(rows) for rows in train_data.values()),
        sum(len(rows) for rows in val_data.values()),
        sum(len(rows) for rows in test_data.values()),
    )
    train_counts = save_image_split(output_dir, "train", train_data, labels, nm.CLASSES)
    val_counts = save_image_split(output_dir, "valid", val_data, labels, nm.CLASSES)
    test_counts = save_image_split(output_dir, "test", test_data, labels, nm.CLASSES)

    metadata = {
        "method": "NetMamba-native-supervised-finetune",
        "few_shot": False,
        "dataset": args.dataset,
        "pcap_backend": split_info["pcap_backend"],
        "pcap_flow_mode": split_info["pcap_flow_mode"],
        "input_features": ["native_packet_bytes"],
        "input_shape": [1, 40, 40],
        "byte_length": 1600,
        "global_labels": labels,
        "local_label_map": {str(g): i for i, g in enumerate(labels)},
        "class_names": {str(g): nm.CLASSES[g] for g in labels},
        "class_to_folder": {
            str(g): f"{i:02d}_{g:02d}_{safe_class_name(nm.CLASSES[g])}"
            for i, g in enumerate(labels)
        },
        "counts": {"train": train_counts, "valid": val_counts, "test": test_counts},
        "split": {
            "outer_train_fraction": args.train_fraction,
            "validation_fraction_total": args.val_fraction,
            "test_fraction_outer": 1.0 - args.train_fraction,
            "split_seed": args.split_seed,
            "train_valid_split": "classwise deterministic split of outer Train pool",
            "netmamba_split_cache_key": cache_key,
            "flow_split_info": split_info,
        },
    }
    atomic_json(output_dir / "metadata.json", metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
