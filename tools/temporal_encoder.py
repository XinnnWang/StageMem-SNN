"""StageMem temporal convolution and its complete-removal ablation."""
from __future__ import annotations

import torch.nn as nn


def build_temporal_encoder(kind: str, channels: int,
                           time_step: int = 1000, **_: object) -> nn.Module:
    kind = kind.lower()
    if kind == "original":
        kernel = time_step // 32
        if kernel <= 0:
            raise ValueError(f"time_step must be at least 32, got {time_step}.")
        return nn.Conv1d(channels, channels, kernel_size=kernel,
                         padding=kernel // 2, groups=channels, bias=False)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"temporal_enc must be 'original' or 'none', got '{kind}'.")
