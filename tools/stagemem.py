"""StageMem: a lightweight SNN with joint spike-state readout.

Structural additions vs V4.2
-----------------------------
spatial_enc   'original' | 'gate'
    'gate'      : inserts ChannelGate(C_in) before encode_C.
                  After forward, net._gate_l1 holds sigmoid(gate).mean()
                  which cv5.run_epoch adds to the loss as L1 regularisation.

temporal_enc  'original' | 'none'
    'original'  : validated k=T//32 depthwise temporal convolution
    'none'      : identity mapping for the no-temporal-convolution ablation

RQ5 spike-rate probe
--------------------
After every forward pass net._last_spike_rate (scalar, differentiable) stores
the mean firing rate across time / batch / channels.  cv5.run_epoch adds
  lambda * (spike_rate - target)^2
to the loss when --spike_reg > 0.

Parameter count (bciiv2a 22ch, beta=2, K=4 phase_membrane):
    spatial_enc  temporal_enc       params
    original     original (k=31)    3480
    gate         original           3502   (+22)
    original     none               2116   (-1364)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from spikingjelly.activation_based import functional, surrogate
from .alif_torch import ChannelWiseALIFTorch
from .readout import build_readout
from .spatial_encoder import ChannelGate
from .temporal_encoder import build_temporal_encoder

try:
    from .alif_cupy import CUPYChannelWiseALIFNode
except Exception:
    CUPYChannelWiseALIFNode = None

class SubjectFiLM(nn.Module):
    """Lightweight, label-free subject conditioning.

    A six-dimensional calibration statistic is mapped to per-hidden-channel
    temporal FiLM parameters and a bounded pre-neuron gain.  The latter is
    threshold-equivalent: multiplying the current before a fixed threshold
    changes excitability without modifying the CuPy neuron's kernel/API.
    The final projection is zero-initialised, so the module starts as the exact
    unconditioned StageMem model.
    """
    def __init__(self, context_dim: int, channels: int, hidden: int, max_gain: float):
        super().__init__()
        self.max_gain = float(max_gain)
        self.net = nn.Sequential(nn.Linear(context_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 3 * channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        temporal_scale, temporal_shift, threshold_gain = self.net(context).chunk(3, dim=-1)
        # Bounded transforms prevent a calibration statistic from destabilising
        # the validated StageMem dynamics.
        return (0.10 * torch.tanh(temporal_scale),
                0.10 * torch.tanh(temporal_shift),
                self.max_gain * torch.tanh(threshold_gain))


class ParameterMatchedMLPHead(nn.Module):
    """A strong global-rate control with a StageMem-matched parameter budget.

    The hidden width is selected automatically so that this two-layer MLP is as
    close as possible to the parameter count of StageMem's linear classifier.
    The exact target, realized count and difference are exposed as attributes
    and are recorded by the experiment runner.  For the paper configurations
    the difference is +2 parameters on IV-2a and exactly zero on IV-2b.
    """

    def __init__(self, in_features: int, out_features: int, target_parameters: int):
        super().__init__()
        if min(in_features, out_features, target_parameters) <= 0:
            raise ValueError("Classifier dimensions and target_parameters must be positive.")

        # Linear(C,H)+Linear(H,O), both with bias:
        #   params = H*(C+O+1)+O
        denominator = in_features + out_features + 1
        ideal = (target_parameters - out_features) / denominator
        candidates = {max(1, int(math.floor(ideal))), max(1, int(math.ceil(ideal)))}
        hidden = min(
            candidates,
            key=lambda h: (abs(h * denominator + out_features - target_parameters), h),
        )
        self.hidden_features = int(hidden)
        self.target_parameters = int(target_parameters)
        self.net = nn.Sequential(
            nn.Linear(in_features, self.hidden_features),
            nn.ReLU(),
            nn.Linear(self.hidden_features, out_features),
        )
        self.actual_parameters = sum(p.numel() for p in self.parameters())
        self.parameter_difference = self.actual_parameters - self.target_parameters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StageMem(nn.Module):
    def __init__(
        self,
        in_channels: int = 22,
        out_num: int = 4,
        beta: float = 2,
        w: float = 0.5,
        surrogate_function: surrogate.Sigmoid = None,
        time_step: int = 1000,
        # ---- RQ3: neuron ----
        neuron: str = "alif",
        alif_backend: str = "cupy",
        learn_threshold: bool = True,
        v_threshold: float = 1.0,
        alif_init_rho: float = 0.5,
        alif_init_b: float = 0.01,
        learn_adapt: bool = True,
        detach_adapt: bool = True,
        # ---- RQ1: readout ----
        readout: str = "phase_membrane",
        phase_k: int = 4,
        readout_shuffle_seed: int = 314159,
        timing_mode: str = "centroid",   # retained for API compatibility
        classifier_head: str = "linear",
        # ---- V6 spatial encoder ----
        spatial_enc: str = "original",    # 'original' | 'gate'
        # ---- V6 temporal encoder ----
        temporal_enc: str = "original",   # original | none
        # ---- LOSO: label-free subject conditioning (off for the baseline) ----
        subject_conditioning: bool = False,
        conditioner_context_dim: int = 6,
        conditioner_hidden: int = 32,
        conditioner_max_gain: float = 0.15,
    ):
        super().__init__()
        if surrogate_function is None:
            surrogate_function = surrogate.Sigmoid()

        tau      = math.exp(-w) + 1
        channels = int(beta * in_channels)
        if channels <= 0:
            raise ValueError("beta * in_channels must produce at least one hidden channel.")

        # ── V6 spatial gate (optional) ────────────────────────────────────
        spatial_enc = spatial_enc.lower()
        if spatial_enc == "gate":
            self.channel_gate: nn.Module | None = ChannelGate(in_channels)
        elif spatial_enc == "original":
            self.channel_gate = None
        else:
            raise ValueError(f"spatial_enc must be 'original' or 'gate', got '{spatial_enc}'.")
        self.spatial_enc = spatial_enc

        # ── Spatial conv (identical to snnv2 / A6) ───────────────────────
        self.encode_C = nn.Conv1d(in_channels, channels, kernel_size=1, bias=False)

        # ── V6 temporal encoder (pluggable) ──────────────────────────────
        temporal_enc = temporal_enc.lower()
        self.encode_T = build_temporal_encoder(
            kind=temporal_enc,
            channels=channels,
            time_step=time_step,
        )
        self.temporal_enc = temporal_enc

        self.bn_T = nn.BatchNorm1d(channels)
        self.subject_conditioner = (
            SubjectFiLM(conditioner_context_dim, channels, conditioner_hidden, conditioner_max_gain)
            if subject_conditioning else None
        )
        self.conditioner_context_dim = int(conditioner_context_dim)

        # ── RQ3 neuron ────────────────────────────────────────────────────
        neuron = neuron.lower()
        valid_neurons = ("lif", "plif", "alif")
        if neuron not in valid_neurons:
            raise ValueError(
                f"neuron must be one of {valid_neurons}, got '{neuron}'.")
        self.neuron_kind = neuron
        self.alif_backend = alif_backend.lower()
        # Paper ablation controls:
        #   LIF  = fixed membrane time constant, fixed threshold, no adaptation
        #   PLIF = learnable membrane time constant, fixed threshold, no adaptation
        #   ALIF = learnable membrane time constant/base threshold + adaptation
        _learn_tau = neuron in ("plif", "alif")
        _adaptive = neuron == "alif"
        _learn_threshold = bool(learn_threshold) if neuron == "alif" else False
        neuron_kwargs = dict(
            num_channels=channels,
            init_tau=tau,
            v_threshold=v_threshold,
            learn_threshold=_learn_threshold,
            adaptive=_adaptive,
            learn_tau=_learn_tau,
            init_rho=alif_init_rho,
            init_b=alif_init_b,
            learn_adapt=learn_adapt,
            detach_reset=True,
            detach_adapt=detach_adapt,
            surrogate_function=surrogate_function,
        )
        if self.alif_backend == "cupy":
            if CUPYChannelWiseALIFNode is None:
                raise ModuleNotFoundError(
                    "alif_backend='cupy' needs CuPy/CUDA. Pass alif_backend='torch'."
                )
            self.neuron = CUPYChannelWiseALIFNode(**neuron_kwargs)
        elif self.alif_backend == "torch":
            self.neuron = ChannelWiseALIFTorch(**neuron_kwargs)
        else:
            raise ValueError("alif_backend must be 'cupy' or 'torch'.")

        # ── RQ1 readout + classifier ──────────────────────────────────────
        self.readout_kind = readout.lower()
        self.readout = build_readout(
            self.readout_kind, time_step=time_step, phase_k=phase_k,
            timing_mode=timing_mode,
            readout_shuffle_seed=readout_shuffle_seed,
        )
        self._needs_membrane = bool(getattr(self.readout, "needs_membrane", False))
        feat_dim = self.readout.out_features(channels)
        self.classifier_head_kind = str(classifier_head).lower()
        if self.classifier_head_kind == "linear":
            self.Classify = nn.Linear(feat_dim, out_num)
            self.classifier_parameter_target = sum(
                p.numel() for p in self.Classify.parameters()
            )
        elif self.classifier_head_kind == "stagemem_matched_mlp":
            if self.readout_kind != "mean":
                raise ValueError(
                    "classifier_head='stagemem_matched_mlp' is a capacity control "
                    "for readout='mean' only."
                )
            target = channels * (phase_k + 1) * out_num + out_num
            self.Classify = ParameterMatchedMLPHead(feat_dim, out_num, target)
            self.classifier_parameter_target = int(target)
        else:
            raise ValueError(
                "classifier_head must be 'linear' or 'stagemem_matched_mlp'."
            )
        self.classifier_parameter_actual = sum(
            p.numel() for p in self.Classify.parameters()
        )
        self.classifier_parameter_difference = (
            self.classifier_parameter_actual - self.classifier_parameter_target
        )

        self.channels = channels

        # RQ5 probe attributes (set during forward, read by cv5.run_epoch)
        self._last_spike_rate: torch.Tensor | None = None
        self._last_potential_acs: int = channels * int(time_step)
        self._gate_l1: torch.Tensor | None = None

        functional.set_step_mode(self, step_mode="m")

    def _encode_input(self, x: torch.Tensor,
                      subject_context: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the continuous front-end and return neuron current [T,B,C]."""
        if self.channel_gate is not None:
            x = self.channel_gate(x)
            self._gate_l1 = torch.sigmoid(self.channel_gate.gate).mean()
        else:
            self._gate_l1 = None
        x = self.encode_C(x)
        x = self.encode_T(x)
        x = self.bn_T(x)
        if self.subject_conditioner is not None:
            if subject_context is None:
                raise ValueError("subject_conditioning=True requires subject_context [B, D].")
            if subject_context.ndim != 2 or subject_context.shape[0] != x.shape[0]:
                raise ValueError("subject_context must have shape [batch, context_dim].")
            if subject_context.shape[1] != self.conditioner_context_dim:
                raise ValueError(
                    f"Expected context_dim={self.conditioner_context_dim}, got {subject_context.shape[1]}.")
            t_scale, t_shift, threshold_gain = self.subject_conditioner(subject_context)
            x = x * (1.0 + t_scale.unsqueeze(-1)) + t_shift.unsqueeze(-1)
        else:
            threshold_gain = None
        x = x.permute(2, 0, 1).contiguous()
        if threshold_gain is not None:
            x = x * (1.0 + threshold_gain.unsqueeze(0))
        return x

    def forward_dynamics(
        self, x: torch.Tensor, subject_context: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Return logits, readout features, spikes and membranes for analysis.

        This method is intended for online/dynamics/interpretability experiments;
        the standard ``forward`` path remains unchanged for training.
        """
        current = self._encode_input(x, subject_context)
        spike_seq, v_seq = self.neuron(current, return_v=True)
        feat = self.readout(spike_seq, v_seq) if self._needs_membrane else self.readout(spike_seq)
        logits = self.Classify(feat)
        self._last_spike_rate = spike_seq.float().mean()
        self._last_potential_acs = int(spike_seq.shape[0] * spike_seq.shape[2])
        return {
            "logits": logits,
            "features": feat,
            "spike_seq": spike_seq,
            "membrane_seq": v_seq,
            "input_current": current,
        }

    def forward(self, x: torch.Tensor, subject_context: torch.Tensor | None = None) -> torch.Tensor:
        x = self._encode_input(x, subject_context)

        if self._needs_membrane:
            spike_seq, v_seq = self.neuron(x, return_v=True)
            feat = self.readout(spike_seq, v_seq)
        else:
            spike_seq = self.neuron(x)
            feat      = self.readout(spike_seq)

        # RQ5: store mean firing rate (differentiable, used by cv5.run_epoch)
        self._last_spike_rate = spike_seq.float().mean()
        self._last_potential_acs = int(spike_seq.shape[0] * spike_seq.shape[2])

        return self.Classify(feat)
