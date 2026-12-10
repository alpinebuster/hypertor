"""Summarize class-wise prototype allocation from a checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.font_manager as fm
import numpy as np
import torch

# `fc-list :lang=zh`
for f in fm.fontManager.ttflist:
    print(f.name)

plt.rcParams["font.family"] = ["TeX Gyre Termes", "AR PL UMing CN"]
plt.rcParams["axes.unicode_minus"] = False


def load_counts(path: Path) -> np.ndarray:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "prototype_class_identity" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain `prototype_class_identity`. "
            "Use a checkpoint trained with the prototype layer enabled."
        )

    identity = torch.as_tensor(checkpoint["prototype_class_identity"]).detach().cpu()
    if identity.ndim != 2 or min(identity.shape) == 0:
        raise ValueError("Expected a non-empty [num_prototypes, num_classes] matrix.")
    if not torch.all((identity == 0) | (identity == 1)) or not torch.all(
        identity.sum(dim=1) == 1
    ):
        raise ValueError("Expected exactly one class assignment per prototype.")

    counts = identity.sum(dim=0).to(torch.int64).numpy()
    if "prototype_shape" in checkpoint and int(checkpoint["prototype_shape"][0]) != int(
        counts.sum()
    ):
        raise ValueError(
            "`prototype_shape` is inconsistent with prototype_class_identity."
        )
    if "prototype_ids_per_class" in checkpoint:
        mapping = checkpoint["prototype_ids_per_class"]
        for c in range(len(counts)):
            ids = sorted(int(i) for i in mapping.get(c, mapping.get(str(c), [])))
            expected = torch.where(identity[:, c] == 1)[0].tolist()
            if ids != expected:
                raise ValueError(
                    f"`prototype_ids_per_class` disagrees with identity for class {c}."
                )

    return counts


def summarize(counts: np.ndarray) -> dict:
    return {
        "num_classes": int(len(counts)),
        "prototypes_per_class": counts.tolist(),
        "total_prototypes": int(counts.sum()),
        "mean_prototypes_per_class": float(counts.mean()),
        "min_prototypes_per_class": int(counts.min()),
        "max_prototypes_per_class": int(counts.max()),
    }


def plot_counts(counts, labels, fixed_p, title, output_dir, lang="en"):
    is_zh = lang == "zh"
    texts = {
        "allocation": "原型分配" if is_zh else "Prototype allocation",
        "xlabel": "原型数量" if is_zh else "Number of prototypes",
        "reference": (
            f"固定原型数量参考线 ($P={fixed_p}$)"
            if is_zh
            else f"Fixed-$P$ reference ($P={fixed_p}$)"
        ),
    }

    fig, ax = plt.subplots(
        figsize=(4.8, max(2.8, 0.32 * len(counts) + 1.25)),
        layout="constrained",
    )
    y = np.arange(len(counts))
    bars = ax.barh(
        y,
        counts,
        height=0.63,
        label=texts["allocation"],
    )

    if fixed_p is not None:
        ax.axvline(
            fixed_p,
            linestyle="--",
            linewidth=1.2,
            color="0.35",
            label=texts["reference"],
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            frameon=False,
            fontsize=8,
        )

    ax.bar_label(bars, padding=4, fontsize=9, fmt="%d")
    ax.set_yticks(y, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel(texts["xlabel"])

    max_p = max(int(counts.max()), fixed_p or 0)
    ax.set_xlim(0, max_p + max(0.7, max_p * 0.15))

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=10)

    filename = "prototype_allocation-zh" if is_zh else "prototype_allocation"
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(
            output_dir / f"{filename}.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint", type=Path, help="Exact path to the final .pt checkpoint"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/vp_allocation")
    )
    parser.add_argument(
        "--fixed-p",
        type=int,
        default=None,
        help="Optional fixed-P reference line (per class)",
    )
    parser.add_argument(
        "--class-names",
        nargs="+",
        help="Optional names in checkpoint column order; default is Class 0, Class 1, ...",
    )
    parser.add_argument(
        "--title", default=None, help="Optional figure title, e.g. SC dataset"
    )
    parser.add_argument(
        "--class-names-zh",
        nargs="+",
        default=None,
        help="Optional Chinese class names in checkpoint column order",
    )
    parser.add_argument(
        "--title-zh",
        default=None,
        help="Optional Chinese figure title",
    )
    args = parser.parse_args()
    if args.fixed_p is not None and args.fixed_p <= 0:
        parser.error("--fixed-p must be positive")

    counts = load_counts(args.checkpoint)
    fixed_p = 3 if args.fixed_p is None else args.fixed_p
    labels = args.class_names or [f"Class {c}" for c in range(len(counts))]
    if len(labels) != len(counts):
        parser.error(f"Expected {len(counts)} class names, got {len(labels)}")
    labels_zh = (
        args.class_names_zh
        or [f"类别 {c}" for c in range(len(counts))]
    )
    if len(labels_zh) != len(counts):
        parser.error(
            f"Expected {len(counts)} Chinese class names, got {len(labels_zh)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize(counts)
    summary.update(
        source=str(args.checkpoint),
        fixed_p_reference=fixed_p,
    )

    print("Prototypes per class:", summary["prototypes_per_class"])
    print("Total prototypes:", summary["total_prototypes"])
    print("Mean prototypes per class:", summary["mean_prototypes_per_class"])
    print("Min prototypes per class:", summary["min_prototypes_per_class"])
    print("Max prototypes per class:", summary["max_prototypes_per_class"])

    with (args.output_dir / "prototype_allocation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "num_prototypes"])
        writer.writerows(
            (c, name, int(n)) for c, (name, n) in enumerate(zip(labels, counts))
        )
    with (args.output_dir / "prototype_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    plot_counts(
        counts,
        labels,
        fixed_p,
        args.title,
        args.output_dir,
        lang="en",
    )
    plot_counts(
        counts,
        labels_zh,
        fixed_p,
        args.title_zh or args.title,
        args.output_dir,
        lang="zh",
    )

    print("Saved results to:", args.output_dir.resolve())


if __name__ == "__main__":
    """
        python scripts/plot_prototype_allocation.py \
            --checkpoint logs/model-10000-0.pt \
            --fixed-p 3 \
            --output-dir results/vp_ablation/sc
    """
    main()
