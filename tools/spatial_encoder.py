"""Optional spatial encoding extensions for StageMem.

ChannelGate
-----------
A per-channel learnable gate placed before encode_C:

    x_gated = sigmoid(gate) * x          gate in R^{C_in}
    loss += lambda * sigmoid(gate).mean() # L1-style sparsity

sigmoid(gate) starts at 0.5 (gate initialised to 0) and learns to suppress
non-informative electrodes (expected: Fz→0, C3/C4/Cz→1).  Training adds a
lightweight L1 term pushed through gate, which is stored as the model
attribute  _gate_l1  so cv5.run_epoch() can include it in the total loss.

The gate adds exactly C_in learnable parameters (22 for bciiv2a-all).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelGate(nn.Module):
    """Learnable per-channel multiplicative gate.

    Args:
        in_channels: Number of EEG input channels (e.g. 22).
    """

    def __init__(self, in_channels: int):
        super().__init__()
        # Initialise at 0 → sigmoid(0) = 0.5 (equal weighting, no bias at start)
        self.gate = nn.Parameter(torch.zeros(in_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T] raw EEG (after optional standardisation)
        Returns:
            x_gated: [B, C, T]  with per-channel attenuation/amplification
        """
        g = torch.sigmoid(self.gate)          # [C]  values in (0, 1)
        return g.unsqueeze(0).unsqueeze(-1) * x  # broadcast over B, T

    @torch.no_grad()
    def gate_weights(self) -> torch.Tensor:
        """Return the learned gate values in [0,1] for inspection/plotting."""
        return torch.sigmoid(self.gate)
