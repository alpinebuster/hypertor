"""Evaluate a native NetMamba best checkpoint on Train/Validation/Test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, SequentialSampler
from torchvision import datasets, transforms

from supervised_common import atomic_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netmamba-root", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--nb-classes", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--byte-length", type=int, default=1600)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def serializable(result):
    payload = {}
    for key in (
        "loss",
        "acc",
        "acc1",
        "acc5",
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
    args = parse_args()
    root = Path(args.netmamba_root).expanduser().resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))
    import models_net_mamba
    from engine import evaluate

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model = models_net_mamba.net_mamba_classifier(
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        byte_length=args.byte_length,
    )
    checkpoint_path = Path(args.output_dir) / "checkpoint-best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model" not in checkpoint:
        raise KeyError(f"{checkpoint_path} does not contain a 'model' state dict")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)

    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    loaders = {}
    class_to_idx = None
    for split in ("train", "valid", "test"):
        dataset = datasets.ImageFolder(
            str(Path(args.data_dir) / split), transform=transform
        )
        if class_to_idx is None:
            class_to_idx = dataset.class_to_idx
        elif dataset.class_to_idx != class_to_idx:
            raise RuntimeError(f"ImageFolder class mapping differs for split={split}")
        loaders[split] = DataLoader(
            dataset,
            sampler=SequentialSampler(dataset),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
        )

    results = {}
    test_stats_path = Path(args.output_dir) / "test_stats.json"
    if test_stats_path.is_file():
        results["test"] = json.loads(test_stats_path.read_text(encoding="utf-8"))
        splits_to_eval = ("train", "valid")
    else:
        splits_to_eval = ("train", "valid", "test")

    for split in splits_to_eval:
        result = evaluate(loaders[split], model, device)
        results[split] = serializable(result)
        filename = {
            "train": "train_eval_stats.json",
            "valid": "val_eval_stats.json",
            "test": "test_stats.json",
        }[split]
        atomic_json(Path(args.output_dir) / filename, results[split])
        print(
            f"[NetMamba {split}] acc={result['acc']:.4f} weighted_f1={result['weighted_f1']:.4f}"
        )

    atomic_json(
        Path(args.output_dir) / "split_eval_summary.json",
        {
            "class_to_idx": class_to_idx,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
