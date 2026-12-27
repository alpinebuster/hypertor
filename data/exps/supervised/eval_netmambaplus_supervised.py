"""Evaluate a native NetMamba+ best checkpoint on Train/Validation/Test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from supervised_common import atomic_json


BYTE_PACKET_NUM = 10
BYTES_PER_PACKET = 160
BYTE_LEN = BYTE_PACKET_NUM * BYTES_PER_PACKET
BYTE_ENCODING = {
    "encoder": "NetMambaPlus.dataset_mm_bi_common.get_packet_feature",
    "flow_mode": "bi",
    "packets_per_flow": BYTE_PACKET_NUM,
    "header_bytes": 80,
    "payload_bytes": 80,
    "bytes_per_packet": BYTES_PER_PACKET,
    "byte_length": BYTE_LEN,
    "merge_packet_bytes": True,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netmambaplus-root", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--nb-classes", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seqlen", "--seq-len", dest="seqlen", type=int, default=20)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument(
        "--size-key", choices=("sizes", "signed_sizes"), default="signed_sizes"
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not 16 <= args.seqlen <= 1024:
        p.error("--seqlen must be in [16, 1024]")
    return args


def serializable(result):
    payload = {}
    for key in (
        "loss",
        "acc",
        "acc1",
        "acc3",
        "weighted_pre",
        "weighted_rec",
        "weighted_f1",
        "cm",
        "pre_per_class",
        "rec_per_class",
        "f1_per_class",
        "support_per_class",
    ):
        if key not in result:
            continue
        value = result[key]
        payload[key] = value.tolist() if hasattr(value, "tolist") else value
    return payload


def main():
    args_cli = parse_args()
    data_dir = Path(args_cli.data_dir).expanduser().resolve()
    metadata_path = data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Supervised dataset metadata not found: {metadata_path}")
    data_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        data_metadata.get("byte_encoding") != BYTE_ENCODING
        or data_metadata.get("byte_length") != BYTE_LEN
        or data_metadata.get("byte_debias") not in ("zero_ip_port", "none")
        or data_metadata.get("sequence_length") != args_cli.seqlen
    ):
        raise RuntimeError(
            "NetMamba+ supervised data does not use the native bidirectional "
            "10x160 byte layout; regenerate it with prepare_netmambaplus_supervised.py"
        )

    root = Path(args_cli.netmambaplus_root).expanduser().resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))

    from engine_mm import evaluate
    from util.arg_fine_tune import get_args_parser
    from util.loader_data import get_data_loader
    from util.loader_model import get_model_classifier

    device = torch.device(args_cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    args = get_args_parser().parse_args([])
    args.model = "fuse3_mamba_classifier"
    args.dataset_type = "byte_size_interval"
    args.num_packet = BYTE_PACKET_NUM
    args.num_packet_byte = BYTES_PER_PACKET
    args.stride_size = 4
    args.seq_len = args_cli.seqlen
    args.size_key = args_cli.size_key
    args.nb_classes = args_cli.nb_classes
    args.data_path = args_cli.data_dir
    args.batch_size = args_cli.batch_size
    args.num_workers = args_cli.num_workers
    args.pin_mem = True
    args.seed = 0
    args.average = "weighted"
    args.device = str(device)

    model = get_model_classifier(args)
    checkpoint_path = Path(args_cli.output_dir) / "checkpoint-best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model" not in checkpoint:
        raise KeyError(f"{checkpoint_path} does not contain a 'model' state dict")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)

    results = {}
    label_mapping = None
    test_stats_path = Path(args_cli.output_dir) / "test_stats.json"
    if test_stats_path.is_file():
        results["test"] = json.loads(test_stats_path.read_text(encoding="utf-8"))
        splits_to_eval = ("train", "valid")
    else:
        splits_to_eval = ("train", "valid", "test")

    for split in splits_to_eval:
        data_file = "data-valid.json" if split == "valid" else f"data-{split}.json"
        loader, idx2label = get_data_loader(
            args,
            str(Path(args.data_path) / data_file),
            random_sampler=False,
        )
        current_mapping = {str(k): v for k, v in idx2label.items()}
        if label_mapping is None:
            label_mapping = current_mapping
        elif current_mapping != label_mapping:
            raise RuntimeError(f"JSON label mapping differs for split={split}")

        result = evaluate(loader, model, device, args)
        results[split] = serializable(result)
        filename = {
            "train": "train_eval_stats.json",
            "valid": "val_eval_stats.json",
            "test": "test_stats.json",
        }[split]
        atomic_json(Path(args_cli.output_dir) / filename, results[split])
        print(
            f"[NetMamba+ {split}] acc={result['acc']:.4f} weighted_f1={result['weighted_f1']:.4f}"
        )

    atomic_json(
        Path(args_cli.output_dir) / "split_eval_summary.json",
        {
            "idx2label": label_mapping,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
