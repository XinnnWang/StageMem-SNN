"""Channel-wise ALIF -- PURE-PYTORCH REFERENCE implementation (RQ3).

This is the autograd ground-truth used to validate the fused CuPy kernel in
``alif_cupy.py``. Prefer the fused kernel for GPU runs; use this on CPU or for
gradient checks.

This is a *pure-PyTorch, autograd-based* reference implementation. It vectorizes
over the ``[B, C]`` neuron grid and loops only over the ``T`` time axis, so the
backward pass is produced by autograd and is correct by construction (no
hand-written CUDA backward to get wrong). It is intended for StageMem ablations
study; for full-protocol throughput you can later fuse it into a CuPy kernel the
same way ``channelwise_plif.py`` fuses the static PLIF.

Layout convention (matching the rest of the project): the neuron consumes and
returns ``[T, B, C]`` tensors (time-major, produced after the conv encoder is
permuted).

Dynamics
--------
Membrane (identical to the snnv2 / CUPYChannelWisePLIFNode PLIF when adaptation
is disabled, so the no-adaptation arm is a faithful control)::

    decay_c = sigmoid(w_c)            tau_c = 1 / decay_c
    h_t     = v_{t-1} + decay_c * (x_t - (v_{t-1} - v_reset))
    s_t     = Heaviside(h_t - theta_t)         # sigmoid surrogate in backward
    v_t     = h_t * (1 - s_t) + v_reset * s_t  # hard reset (detach_reset optional)

Adaptive threshold (LSNN-style spike-frequency adaptation, RQ3)::

    rho_c   = sigmoid(w_rho_c)        # per-channel adaptation time constant
    theta_t = theta0_c + b_c * a_{t-1}
    a_t     = rho_c * a_{t-1} + s_t

When ``adaptive=False`` the ``b_c * a_{t-1}`` term vanishes and the neuron is a
plain channel-wise PLIF with learnable ``theta0_c``.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
from torch import nn

from spikingjelly.activation_based import base, surrogate


def _init_w_from_tau(init_tau: float) -> float:
    if init_tau <= 1.0:
        raise ValueError("init_tau must be > 1 so decay = sigmoid(w) lies in (0, 1).")
    return -math.log(float(init_tau) - 1.0)


def _logit(p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError("init value for a sigmoid-parameterized term must be in (0, 1).")
    return math.log(p / (1.0 - p))


class ChannelWiseALIFTorch(base.MemoryModule):
    """Channel-wise adaptive-threshold LIF.

    Parameters are length-``num_channels`` vectors so every hidden channel owns
    its own membrane decay, base threshold, adaptation strength and adaptation
    time constant.

    Args:
        num_channels:   number of hidden channels C.
        init_tau:       initial membrane tau (>1); decay = sigmoid(w) = 1/tau.
        v_threshold:    initial base threshold theta0_c.
        learn_threshold: if True, theta0_c is a trainable parameter.
        adaptive:       if True, enable the adaptive-threshold term (RQ3). If
                        False, the neuron degenerates to channel-wise PLIF.
        init_rho:       initial adaptation time constant in (0, 1); rho = sigmoid(w_rho).
        init_b:         initial adaptation strength b_c.
        learn_adapt:    if True (and adaptive), b_c and w_rho_c are trainable.
        detach_reset:   detach the spike on the reset path (standard SNN trick).
        detach_adapt:   detach the spike that feeds the adaptation recurrence.
                        Default False = let gradients flow (LSNN behaviour).
        v_reset:        reset potential.
        surrogate_function: must be surrogate.Sigmoid (alpha controls sharpness).
    """

    def __init__(
        self,
        num_channels: int,
        init_tau: float = 2.0,
        v_threshold: float = 1.0,
        learn_threshold: bool = True,
        adaptive: bool = True,
        learn_tau: bool = True,
        init_rho: float = 0.9,
        init_b: float = 0.1,
        learn_adapt: bool = True,
        detach_reset: bool = True,
        detach_adapt: bool = False,
        v_reset: float = 0.0,
        surrogate_function: surrogate.Sigmoid = None,
    ):
        super().__init__()
        if num_channels <= 0:
            raise ValueError("num_channels must be positive.")
        if surrogate_function is None:
            surrogate_function = surrogate.Sigmoid()
        if not isinstance(surrogate_function, surrogate.Sigmoid):
            raise TypeError("CUPYChannelWiseALIFNode currently supports surrogate.Sigmoid only.")

        self.num_channels = int(num_channels)
        self.adaptive = bool(adaptive)
        self.v_reset = float(v_reset)
        self.detach_reset = bool(detach_reset)
        self.detach_adapt = bool(detach_adapt)
        self.surrogate_function = surrogate_function
        self.step_mode = "m"
        self.backend = "torch"

        # Membrane decay: decay_c = sigmoid(w_c).
        init_w = _init_w_from_tau(init_tau)
        w_init = torch.full((self.num_channels,), init_w, dtype=torch.float32)
        # learn_tau=True -> PLIF/ALIF (learnable tau); False -> LIF (fixed tau).
        if learn_tau:
            self.w = nn.Parameter(w_init)
        else:
            self.register_buffer("w", w_init)

        # Base threshold theta0_c.
        theta_init = torch.full((self.num_channels,), float(v_threshold), dtype=torch.float32)
        if learn_threshold:
            self.theta0 = nn.Parameter(theta_init)
        else:
            self.register_buffer("theta0", theta_init)

        # Adaptive-threshold terms.
        if self.adaptive:
            w_rho_init = torch.full((self.num_channels,), _logit(init_rho), dtype=torch.float32)
            b_init = torch.full((self.num_channels,), float(init_b), dtype=torch.float32)
            if learn_adapt:
                self.w_rho = nn.Parameter(w_rho_init)
                self.b = nn.Parameter(b_init)
            else:
                self.register_buffer("w_rho", w_rho_init)
                self.register_buffer("b", b_init)
        else:
            # Keep attributes present so state_dict / repr stay stable across arms.
            self.register_buffer("w_rho", torch.empty(0))
            self.register_buffer("b", torch.empty(0))

        # Stateful memories (reset by functional.reset_net).
        self.register_memory("v", self.v_reset)   # membrane potential
        self.register_memory("a", 0.0)             # adaptation variable

    # ---- derived quantities ------------------------------------------------
    @property
    def decay_c(self) -> torch.Tensor:
        return torch.sigmoid(self.w)

    @property
    def tau_c(self) -> torch.Tensor:
        return self.decay_c.reciprocal()

    @property
    def rho_c(self) -> torch.Tensor:
        if not self.adaptive:
            raise AttributeError("rho_c is only defined when adaptive=True.")
        return torch.sigmoid(self.w_rho)

    @property
    def supported_backends(self):
        return ("torch",)

    # ---- helpers -----------------------------------------------------------
    def _init_state(self, x0: torch.Tensor, name: str, reset_value: float) -> torch.Tensor:
        mem = getattr(self, name)
        if isinstance(mem, float):
            return torch.full_like(x0, mem)
        if mem.shape != x0.shape:
            return torch.full_like(x0, reset_value)
        return mem.to(device=x0.device, dtype=x0.dtype)

    # ---- forward -----------------------------------------------------------
    def multi_step_forward(
        self, x_seq: torch.Tensor, return_v: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if x_seq.ndim != 3:
            raise ValueError(f"Expected [T, B, C], got {tuple(x_seq.shape)}")
        if x_seq.shape[-1] != self.num_channels:
            raise ValueError(f"Expected C={self.num_channels} channels, got C={x_seq.shape[-1]}.")
        if x_seq.dtype != torch.float32:
            x_seq = x_seq.float()

        T = x_seq.shape[0]
        decay = self.decay_c                              # [C]
        theta0 = self.theta0                              # [C]
        if self.adaptive:
            rho = self.rho_c                              # [C]
            b = self.b                                    # [C]

        v = self._init_state(x_seq[0], "v", self.v_reset)  # [B, C]
        a = self._init_state(x_seq[0], "a", 0.0)           # [B, C]

        spikes = []
        membranes = [] if return_v else None
        for t in range(T):
            x_t = x_seq[t]
            h = v + decay * (x_t - (v - self.v_reset))     # PLIF membrane update
            if self.adaptive:
                theta = theta0 + b * a
            else:
                theta = theta0
            s = self.surrogate_function(h - theta)         # heaviside fwd, sigmoid bwd
            s_reset = s.detach() if self.detach_reset else s
            v = h * (1.0 - s_reset) + self.v_reset * s_reset
            if self.adaptive:
                s_adapt = s.detach() if self.detach_adapt else s
                a = rho * a + s_adapt
            spikes.append(s)
            if return_v:
                membranes.append(v)

        spike_seq = torch.stack(spikes, dim=0)             # [T, B, C]

        # Carry detached state across mini-batches (cheap safety even if a caller
        # forgets functional.reset_net).
        self.v = v.detach()
        self.a = a.detach() if self.adaptive else 0.0

        if return_v:
            return spike_seq, torch.stack(membranes, dim=0)
        return spike_seq

    def single_step_forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError("CUPYChannelWiseALIFNode runs in multi-step mode only.")

    def extra_repr(self) -> str:
        learn_thr = isinstance(self.theta0, nn.Parameter)
        return (
            f"num_channels={self.num_channels}, adaptive={self.adaptive}, "
            f"learn_threshold={learn_thr}, detach_reset={self.detach_reset}, "
            f"detach_adapt={self.detach_adapt}, step_mode={self.step_mode}, backend={self.backend}"
        )
