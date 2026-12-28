"""Parameter initializers matching TensorFlow layer defaults."""

from __future__ import annotations

import torch.nn as nn


def init_glorot_uniform(module: nn.Module) -> None:
    """Apply tf.layers Dense/Conv default kernel and bias initialization."""
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
