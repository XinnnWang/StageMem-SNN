"""Readout heads for StageMem-SNN and its paper ablations.

The canonical StageMem readout concatenates K non-overlapping phase-wise spike
rates with one membrane summary.  ``phase_membrane`` is retained as a backwards-
compatible alias of ``phase_membrane_mean``.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def _phase_bounds(T: int, K: int) -> list[tuple[int, int]]:
    if T <= 0 or K <= 0:
        raise ValueError(f"T and K must be positive, got T={T}, K={K}.")
    if K > T:
        raise ValueError(f"phase_k={K} cannot exceed sequence length T={T}.")
    edges = torch.linspace(0, T, K + 1, dtype=torch.int64).tolist()
    return [(int(edges[i]), int(edges[i + 1])) for i in range(K)]


def _pool_membrane(v_seq: torch.Tensor, mode: str) -> torch.Tensor:
    """Pool [T,B,C] membrane trajectories into [B,C]."""
    mode = str(mode).lower()
    if mode == "mean":
        return v_seq.mean(0)
    if mode == "last":
        return v_seq[-1]
    if mode == "max":
        return v_seq.max(dim=0).values
    raise ValueError(f"Unknown membrane_pool='{mode}'. Choose mean, last or max.")


class MeanReadout(nn.Module):
    """Traditional rate code: mean spike rate over the complete trial."""
    needs_membrane = False
    feature_blocks = ("mean_spike",)

    def out_features(self, channels: int) -> int:
        return channels

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        del v_seq
        return spike_seq.mean(0)


class PhaseMembraneReadout(nn.Module):
    """K phase spike rates plus one configurable membrane summary."""
    needs_membrane = True

    def __init__(self, phase_k: int = 4, membrane_pool: str = "mean"):
        super().__init__()
        if phase_k <= 0:
            raise ValueError("phase_k must be at least 1.")
        membrane_pool = str(membrane_pool).lower()
        if membrane_pool not in ("mean", "last", "max"):
            raise ValueError("membrane_pool must be mean, last or max.")
        self.phase_k = int(phase_k)
        self.membrane_pool = membrane_pool

    @property
    def feature_blocks(self) -> tuple[str, ...]:
        return tuple([f"stage_{i + 1}" for i in range(self.phase_k)]
                     + [f"membrane_{self.membrane_pool}"])

    def out_features(self, channels: int) -> int:
        return channels * (self.phase_k + 1)

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        if v_seq is None:
            raise ValueError("phase_membrane requires the membrane sequence.")
        T = spike_seq.shape[0]
        phase_spikes = torch.cat(
            [spike_seq[lo:hi].mean(0) for lo, hi in _phase_bounds(T, self.phase_k)],
            dim=-1,
        )
        membrane = _pool_membrane(v_seq, self.membrane_pool)
        return torch.cat([phase_spikes, membrane], dim=-1)


class RepeatedGlobalMembraneReadout(nn.Module):
    """Dimension-matched control: repeated global rate plus membrane mean.

    The output has exactly the same ``(K + 1) * C`` dimensionality as the
    canonical StageMem readout, but the K spike blocks are identical.  Thus it
    controls classifier dimensionality/parameter count without retaining any
    stage-specific temporal organisation.
    """
    needs_membrane = True

    def __init__(self, phase_k: int = 4):
        super().__init__()
        if phase_k <= 0:
            raise ValueError("phase_k must be at least 1.")
        self.phase_k = int(phase_k)

    @property
    def feature_blocks(self) -> tuple[str, ...]:
        return tuple(
            [f"global_rate_repeat_{i + 1}" for i in range(self.phase_k)]
            + ["membrane_mean"]
        )

    def out_features(self, channels: int) -> int:
        return channels * (self.phase_k + 1)

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        if v_seq is None:
            raise ValueError(
                "repeated_global_membrane requires the membrane sequence."
            )
        global_rate = spike_seq.mean(0)
        membrane = _pool_membrane(v_seq, "mean")
        return torch.cat([global_rate] * self.phase_k + [membrane], dim=-1)


class ShuffledPhaseMembraneReadout(nn.Module):
    """Dimension-matched control with a fixed random time-to-stage assignment.

    A deterministic permutation assigns time samples to K non-contiguous bins.
    Bin sizes and the total spike count are preserved, while contiguous stage
    organisation is destroyed.  The assignment is fixed for training and test
    and is stored in the module state for exact reproducibility.
    """
    needs_membrane = True

    def __init__(self, time_step: int, phase_k: int = 4,
                 shuffle_seed: int = 314159):
        super().__init__()
        if time_step <= 0:
            raise ValueError("time_step must be at least 1.")
        if phase_k <= 0:
            raise ValueError("phase_k must be at least 1.")
        if phase_k > time_step:
            raise ValueError(
                f"phase_k={phase_k} cannot exceed time_step={time_step}."
            )
        self.time_step = int(time_step)
        self.phase_k = int(phase_k)
        self.shuffle_seed = int(shuffle_seed)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.shuffle_seed)
        self.register_buffer(
            "time_permutation",
            torch.randperm(self.time_step, generator=generator),
            persistent=True,
        )

    @property
    def feature_blocks(self) -> tuple[str, ...]:
        return tuple(
            [f"shuffled_stage_{i + 1}" for i in range(self.phase_k)]
            + ["membrane_mean"]
        )

    def out_features(self, channels: int) -> int:
        return channels * (self.phase_k + 1)

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        if v_seq is None:
            raise ValueError(
                "shuffled_phase_membrane requires the membrane sequence."
            )
        if spike_seq.shape[0] != self.time_step:
            raise ValueError(
                "Sequence length changed after constructing the shuffled-stage "
                f"control: expected {self.time_step}, got {spike_seq.shape[0]}."
            )
        shuffled = spike_seq.index_select(0, self.time_permutation)
        shuffled_rates = torch.cat(
            [shuffled[lo:hi].mean(0)
             for lo, hi in _phase_bounds(self.time_step, self.phase_k)],
            dim=-1,
        )
        membrane = _pool_membrane(v_seq, "mean")
        return torch.cat([shuffled_rates, membrane], dim=-1)


class PhaseOnlyReadout(nn.Module):
    """Mean spike rate in each of K non-overlapping temporal phases."""
    needs_membrane = False

    def __init__(self, phase_k: int = 4):
        super().__init__()
        if phase_k <= 0:
            raise ValueError("phase_k must be at least 1.")
        self.phase_k = int(phase_k)

    @property
    def feature_blocks(self) -> tuple[str, ...]:
        return tuple(f"stage_{i + 1}" for i in range(self.phase_k))

    def out_features(self, channels: int) -> int:
        return channels * self.phase_k

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        del v_seq
        T = spike_seq.shape[0]
        return torch.cat(
            [spike_seq[lo:hi].mean(0) for lo, hi in _phase_bounds(T, self.phase_k)],
            dim=-1,
        )


class MembraneReadout(nn.Module):
    """Membrane-only readout using mean, last-step or temporal maximum pooling."""
    needs_membrane = True

    def __init__(self, membrane_pool: str = "mean"):
        super().__init__()
        membrane_pool = str(membrane_pool).lower()
        if membrane_pool not in ("mean", "last", "max"):
            raise ValueError("membrane_pool must be mean, last or max.")
        self.membrane_pool = membrane_pool
        self.feature_blocks = (f"membrane_{membrane_pool}",)

    def out_features(self, channels: int) -> int:
        return channels

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        del spike_seq
        if v_seq is None:
            raise ValueError("membrane readout requires the membrane sequence.")
        return _pool_membrane(v_seq, self.membrane_pool)


class TTFSReadout(nn.Module):
    """Differentiable time-to-first-spike latency code."""
    needs_membrane = False
    feature_blocks = ("ttfs",)

    def out_features(self, channels: int) -> int:
        return channels

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        del v_seq
        T = spike_seq.shape[0]
        s = spike_seq.clamp(0.0, 1.0)
        no_spike = (1.0 - s).clamp(min=1e-6)
        cprod = torch.cumprod(no_spike, dim=0)
        prior = torch.ones_like(cprod)
        prior[1:] = cprod[:-1]
        first_p = s * prior
        t_idx = torch.arange(
            T, device=spike_seq.device, dtype=spike_seq.dtype
        ).view(T, 1, 1)
        fired = first_p.sum(0)
        latency = (first_p * t_idx).sum(0) + (T - 1) * (1.0 - fired)
        return latency / max(T - 1, 1)


class ISIReadout(nn.Module):
    """Mean inter-spike interval proxy and temporal spike spread."""
    needs_membrane = False
    feature_blocks = ("isi_mean", "isi_spread")

    def out_features(self, channels: int) -> int:
        return channels * 2

    def forward(self, spike_seq: torch.Tensor,
                v_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        del v_seq
        T = spike_seq.shape[0]
        s = spike_seq.clamp(0.0, 1.0)
        count = s.sum(0)
        mean_isi = 1.0 / (count + 1.0)
        t_idx = torch.arange(
            T, device=spike_seq.device, dtype=spike_seq.dtype
        ).view(T, 1, 1)
        centroid = (s * t_idx).sum(0) / (count + 1e-6)
        variance = (s * (t_idx - centroid.unsqueeze(0)).square()).sum(0) / (count + 1e-6)
        spread = torch.sqrt(variance + 1e-6) / max(T - 1, 1)
        return torch.cat([mean_isi, spread], dim=-1)


# Backwards-compatible public name used by older scripts.
MembraneOnlyReadout = MembraneReadout

READOUTS = (
    "phase_membrane", "phase_membrane_mean", "phase_membrane_last",
    "phase_membrane_max", "phase_only", "membrane_only", "membrane_mean",
    "membrane_last", "membrane_max", "mean", "ttfs", "isi",
    "repeated_global_membrane", "shuffled_phase_membrane",
)


def build_readout(kind: str, time_step: int, phase_k: int = 4,
                  timing_mode: str = "centroid",
                  readout_shuffle_seed: int = 314159,
                  **_: object) -> nn.Module:
    """Build a readout head; legacy keywords are ignored safely."""
    del timing_mode
    kind = kind.lower()
    if kind in ("phase_membrane", "phase_membrane_mean"):
        return PhaseMembraneReadout(phase_k=phase_k, membrane_pool="mean")
    if kind == "phase_membrane_last":
        return PhaseMembraneReadout(phase_k=phase_k, membrane_pool="last")
    if kind == "phase_membrane_max":
        return PhaseMembraneReadout(phase_k=phase_k, membrane_pool="max")
    if kind == "phase_only":
        return PhaseOnlyReadout(phase_k=phase_k)
    if kind == "repeated_global_membrane":
        return RepeatedGlobalMembraneReadout(phase_k=phase_k)
    if kind == "shuffled_phase_membrane":
        return ShuffledPhaseMembraneReadout(
            time_step=time_step,
            phase_k=phase_k,
            shuffle_seed=readout_shuffle_seed,
        )
    if kind in ("membrane_only", "membrane_mean"):
        return MembraneReadout("mean")
    if kind == "membrane_last":
        return MembraneReadout("last")
    if kind == "membrane_max":
        return MembraneReadout("max")
    if kind == "mean":
        return MeanReadout()
    if kind == "ttfs":
        return TTFSReadout()
    if kind == "isi":
        return ISIReadout()
    raise ValueError(f"Unknown readout '{kind}'. Choose from {READOUTS}.")
