"""SNN complexity / energy metrics, aligned with the baseline paper.

Baseline: Zhang et al., "A lightweight spiking neural network for EEG-based
motor imagery classification", Neural Networks 191 (2025) 107741.

Paper's energy model (Eq. 9, 45 nm, 32-bit):
    Energy = E_MAC * N_MAC + E_AC * N_AC * sparsity
    E_MAC = 4.6 pJ, E_AC = 0.9 pJ
where N_MAC / N_AC are the multiply-accumulate / accumulate operation counts and
`sparsity` is the mean spiking rate. We report N_MAC, N_AC, sparsity and Energy
so ablation rows are directly comparable to the paper's Table 5/6.

Convention here (per trial):
  * N_MAC: analog multiply-accumulates from Conv1d + Linear layers (always-on).
  * N_AC : accumulate ops driven by spikes = sparsity * (hidden * T), i.e. the
           event-driven cost of collapsing the spike train in the readout.
  * sparsity: measured mean firing rate (spikes / neuron / time-step).
These are architecture-agnostic proxies computed from real layer shapes + the
measured firing rate, so they track the paper's methodology closely.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

E_MAC_PJ = 4.6
E_AC_PJ = 0.9


def count_param_macs(net: nn.Module, time_samples: int) -> int:
    """Analog MACs per trial from Conv1d and Linear layers (padding='same' assumed)."""
    macs = 0
    for m in net.modules():
        if isinstance(m, nn.Conv1d):
            out_ch, in_ch_per_group, k = m.out_channels, m.in_channels // m.groups, m.kernel_size[0]
            multiplier = int(getattr(m, "mac_multiplier", 1))
            macs += multiplier * out_ch * in_ch_per_group * k * int(time_samples)
        elif isinstance(m, nn.Conv2d):
            out_ch, in_ch_per_group = m.out_channels, m.in_channels // m.groups
            kh, kw = m.kernel_size
            macs += out_ch * in_ch_per_group * kh * kw * int(time_samples)
        elif isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features
    return int(macs)


def count_params(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def energy_pj(n_mac: float, n_ac: float, sparsity: float) -> float:
    """Paper Eq. 9. n_ac here is the *potential* AC count; sparsity scales it."""
    return E_MAC_PJ * n_mac + E_AC_PJ * n_ac * sparsity


@torch.no_grad()
def measure_sparsity(net: nn.Module, loader, device) -> float:
    """Mean firing rate over a data loader (uses StageMem._last_spike_rate)."""
    net.eval()
    rates = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        _ = net(xb)
        r = getattr(net, "_last_spike_rate", None)
        if r is not None:
            rates.append(float(r.detach().cpu()))
        _reset(net)
    return float(np.mean(rates)) if rates else float("nan")


def _reset(net):
    # Local import avoids a hard dependency cycle with cv5.
    for m in net.modules():
        if hasattr(m, "reset"):
            try:
                m.reset()
            except Exception:
                pass


def snn_metrics(net: nn.Module, loader, device, in_channels: int, time_samples: int,
                hidden_channels: int | None = None) -> dict:
    """Full SNN complexity/energy block for one trained model."""
    if hidden_channels is None:
        hidden_channels = int(getattr(net, "channels", in_channels))
    n_mac = count_param_macs(net, time_samples)
    sparsity = measure_sparsity(net, loader, device)
    # Potential AC ops = hidden * T (one accumulate per neuron per step when it spikes)
    n_ac_potential = hidden_channels * int(time_samples)
    n_ac_effective = n_ac_potential * (sparsity if sparsity == sparsity else 0.0)  # NaN-safe
    return {
        "params": count_params(net),
        "n_mac": int(n_mac),
        "n_mac_M": round(n_mac / 1e6, 4),
        "sparsity": round(sparsity, 4) if sparsity == sparsity else float("nan"),
        "n_ac_effective": int(n_ac_effective),
        "n_ac_M": round(n_ac_effective / 1e6, 4),
        "energy_pJ": round(energy_pj(n_mac, n_ac_potential, sparsity if sparsity == sparsity else 0.0), 1),
        "energy_uJ": round(energy_pj(n_mac, n_ac_potential, sparsity if sparsity == sparsity else 0.0) / 1e6, 4),
    }
