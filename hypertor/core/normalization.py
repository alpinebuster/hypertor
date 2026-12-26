"""Normalization layers matching the Google Research HyperTransformer."""

from __future__ import annotations

import torch
from torch import nn


class HyperTransformerBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d with the reference HyperTransformer forward semantics.

    The upstream TensorFlow ConvLayer calls ``BatchNormalization(training=True)``
    for both training and evaluation. The default behavior therefore uses
    current-batch moments in both modes. During training, moving moments are
    maintained with TensorFlow's defaults; during evaluation they are not used.

    ``use_running_stats_in_eval=True`` is an explicit ablation that switches to
    ordinary running-stat inference. ``_functional_no_running_update`` lets
    MAML compute differentiable inner-loop gradients without mutating captured
    running-stat buffers; its caller refreshes those buffers in a separate
    no-grad forward.
    """

    REFERENCE_EPS = 1e-3
    # TensorFlow: moving = old * 0.99 + batch * 0.01.
    # PyTorch's momentum denotes the batch contribution.
    REFERENCE_TORCH_MOMENTUM = 0.01

    def __init__(
        self,
        num_features: int,
        *,
        affine: bool = True,
        use_running_stats_in_eval: bool = False,
    ) -> None:
        super().__init__(
            num_features,
            eps=self.REFERENCE_EPS,
            momentum=self.REFERENCE_TORCH_MOMENTUM,
            affine=affine,
            track_running_stats=True,
        )
        self.use_running_stats_in_eval = bool(use_running_stats_in_eval)
        self._functional_no_running_update = False

    def _batch_moments(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        work = (
            input.float()
            if input.dtype in (torch.float16, torch.bfloat16)
            else input
        )
        mean = work.mean(dim=(0, 2, 3), keepdim=True)
        variance = work.var(dim=(0, 2, 3), correction=0, keepdim=True)
        return mean, variance

    def _update_running_moments(
        self, mean: torch.Tensor, variance: torch.Tensor
    ) -> None:
        if not self.track_running_stats:
            return
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            if self.momentum is None:
                factor = 1.0 / float(self.num_batches_tracked)
            else:
                factor = self.momentum
            batch_mean = mean.detach().reshape(-1).to(self.running_mean.dtype)
            batch_variance = variance.detach().reshape(-1).to(self.running_var.dtype)
            self.running_mean.mul_(1.0 - factor).add_(batch_mean, alpha=factor)
            self.running_var.mul_(1.0 - factor).add_(batch_variance, alpha=factor)

    def _apply_affine(
        self,
        normalized: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if weight is not None:
            normalized = normalized * weight.reshape(1, -1, 1, 1)
        if bias is not None:
            normalized = normalized + bias.reshape(1, -1, 1, 1)
        return normalized

    def forward_with_affine(
        self,
        input: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply reference BN using caller-supplied affine parameters."""
        if (
            not self.training
            and self.use_running_stats_in_eval
            and not self._functional_no_running_update
        ):
            work = input.float() if input.dtype in (torch.float16, torch.bfloat16) else input
            mean = self.running_mean.reshape(1, -1, 1, 1).to(work.dtype)
            variance = self.running_var.reshape(1, -1, 1, 1).to(work.dtype)
            normalized = (work - mean) * torch.rsqrt(variance + self.eps)
        else:
            mean, variance = self._batch_moments(input)
            if self.training and not self._functional_no_running_update:
                self._update_running_moments(mean, variance)
            work = input.float() if input.dtype in (torch.float16, torch.bfloat16) else input
            normalized = (work - mean) * torch.rsqrt(variance + self.eps)
        normalized = self._apply_affine(normalized, weight, bias)
        return normalized.to(input.dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.forward_with_affine(input, self.weight, self.bias)
