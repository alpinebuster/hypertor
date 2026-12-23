"""Class-balanced metrics for few-shot episodes with variable per-class Q."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def class_balanced_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Average per-class CE so classes with more Query rows are not overweighted."""
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.numel():
        raise ValueError(
            f"Expected logits [N,C] and labels [N], got {tuple(logits.shape)} "
            f"and {tuple(labels.shape)}"
        )
    classes = torch.unique(labels, sorted=True)
    if classes.numel() == 0:
        raise ValueError("Cannot compute class-balanced loss for an empty episode")
    losses = []
    for label in classes:
        mask = labels == label
        losses.append(
            F.cross_entropy(
                logits[mask],
                labels[mask],
                label_smoothing=label_smoothing,
            )
        )
    return torch.stack(losses).mean()


def class_balanced_accuracy(
    predictions: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Mean of per-class accuracies; ``predictions`` may be logits or class IDs."""
    if predictions.ndim == 2:
        predictions = predictions.argmax(dim=-1)
    if (
        predictions.ndim != 1
        or labels.ndim != 1
        or predictions.numel() != labels.numel()
    ):
        raise ValueError("Expected class IDs [N] (or logits [N,C]) and labels [N]")
    classes = torch.unique(labels, sorted=True)
    if classes.numel() == 0:
        raise ValueError("Cannot compute class-balanced accuracy for an empty episode")
    scores = [
        (predictions[labels == label] == labels[labels == label]).float().mean()
        for label in classes
    ]
    return torch.stack(scores).mean()
