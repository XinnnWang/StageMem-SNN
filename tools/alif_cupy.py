"""Fused CuPy kernels for channel-wise ALIF (Adaptive-threshold LIF) neurons -- RQ3.

This mirrors ``channelwise_plif.py`` and adds a second recurrent state, the
adaptation variable ``a``, plus a time-varying threshold. One CUDA thread owns
one flattened ``(batch, channel)`` neuron and sweeps all time steps, so both the
forward and the BPTT loops stay inside CUDA (no Python loop over the 1000 EEG
samples). Float32 only, by design.

Forward (per neuron, step t)::

    h_t     = v_{t-1} + decay_c * (x_t - (v_{t-1} - v_reset))
    theta_t = theta0_c + b_c * a_{t-1}
    s_t     = [ h_t >= theta_t ]
    v_t     = h_t * (1 - s_t) + v_reset * s_t            # hard reset
    a_t     = rho_c * a_{t-1} + s_t

Backward derivation (see README_alif_cupy.md for the full write-up). Two adjoint
accumulators are carried in reverse time:

    grad_h : the membrane adjoint dL/dh_{t+1}
    grad_a : the adaptation adjoint dL/da_{t+1}

With over_th = h_t - theta_t and sigma' the sigmoid surrogate gradient::

    grad_V_{t+1}     = grad_h * (1 - decay_c) + grad_v_seq[t]
    reset_spike_grad = 0 (detach_reset) else grad_V_{t+1} * (v_reset - h_t)
    adapt_spike_grad = 0 (detach_adapt) else grad_a
    grad_to_spike    = grad_spike_seq[t] + reset_spike_grad + adapt_spike_grad
    grad_theta_t     = - grad_to_spike * sigma'
    dL/dtheta0_c    += grad_theta_t
    dL/db_c         += grad_theta_t * a_{t-1}
    dL/drho_c       += grad_a * a_{t-1}
    grad_h_new       = grad_to_spike * sigma' + grad_V_{t+1} * (1 - s_t)
    grad_a_new       = grad_theta_t * b_c + grad_a * rho_c
    dL/ddecay_c     += (x_t - (v_{t-1} - v_reset)) * grad_h_new
    grad_x_seq[t]    = grad_h_new * decay_c

When ``b_c = rho_c = 0`` (the non-adaptive control) both the forward and the
backward collapse to the static channel-wise PLIF exactly.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch import nn

# SpikingJelly 0.0.0.0.14 checks ``np.int`` in its legacy CuPy extension
# interface. NumPy 2 removed that alias, so restore it before the official
# module is imported. The alias maps to the same built-in integer type used by
# older NumPy releases and does not alter numerical arrays.
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]

from spikingjelly import configure
from spikingjelly.activation_based import base, cuda_utils, surrogate
from spikingjelly.activation_based.auto_cuda import base as cuda_base
from spikingjelly.activation_based.auto_cuda import neuron_kernel

try:
    import cupy
except ModuleNotFoundError as exc:  # pragma: no cover - exercised on non-CUDA hosts
    cupy = None
    _cupy_import_error: Optional[BaseException] = exc
else:
    _cupy_import_error = None


def _require_cupy() -> None:
    if cupy is None:
        raise ModuleNotFoundError(
            "CUPYChannelWiseALIFNode requires CuPy. Install a cupy-cuda* package "
            "matching the local CUDA toolkit, or use alif_backend='torch'."
        ) from _cupy_import_error


def _init_w_from_tau(init_tau: float) -> float:
    if init_tau <= 1.0:
        raise ValueError("init_tau must be > 1 so decay = sigmoid(w) lies in (0, 1).")
    return -math.log(float(init_tau) - 1.0)


def _logit(p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError("init value for a sigmoid-parameterized term must be in (0, 1).")
    return math.log(p / (1.0 - p))


# --------------------------------------------------------------------------- #
# CUDA kernels
# --------------------------------------------------------------------------- #
def _make_forward_kernel() -> cuda_base.CKernel2D:
    kernel = cuda_base.CKernel2D(kernel_name="channelwise_alif_fptt_float", reverse=False)
    kernel.add_param(ctype="const int &", cname="channels")
    kernel.add_param(ctype="const float *", cname="decay")
    kernel.add_param(ctype="const float *", cname="b")
    kernel.add_param(ctype="const float *", cname="rho")
    kernel.add_param(ctype="float *", cname="h_seq")
    kernel.add_param(ctype="float *", cname="spike_seq")
    kernel.add_param(ctype="const float *", cname="theta0")
    kernel.add_param(ctype="const float &", cname="v_reset")
    kernel.add_param(ctype="float *", cname="v_v_seq")
    kernel.add_param(ctype="float *", cname="a_seq")
    kernel.add_param(ctype="const float *", cname="x_seq")
    kernel.pre_core = """
                const int c = index % channels;
                const float decay_c = decay[c];
                const float theta0_c = theta0[c];
                const float b_c = b[c];
                const float rho_c = rho[c];
    """
    kernel.core = """
                    const float v_prev = v_v_seq[t];
                    const float a_prev = a_seq[t];
                    const float h = v_prev + decay_c * (x_seq[t] - (v_prev - v_reset));
                    const float theta = theta0_c + b_c * a_prev;
                    const float spike = h >= theta ? 1.0f : 0.0f;
                    h_seq[t] = h;
                    spike_seq[t] = spike;
                    v_v_seq[t + dt] = h * (1.0f - spike) + v_reset * spike;
                    a_seq[t + dt] = rho_c * a_prev + spike;
    """
    return kernel


def _make_backward_kernel(alpha: float, detach_reset: bool, detach_adapt: bool) -> cuda_base.CKernel2D:
    suffix = str(alpha).replace(".", "p").replace("-", "m")
    kernel = cuda_base.CKernel2D(
        kernel_name=f"channelwise_alif_bptt_float_a{suffix}_dr{int(detach_reset)}_da{int(detach_adapt)}",
        reverse=True,
    )
    kernel.add_param(ctype="const int &", cname="channels")
    kernel.add_param(ctype="const float *", cname="decay")
    kernel.add_param(ctype="float *", cname="grad_decay")
    kernel.add_param(ctype="const float *", cname="b")
    kernel.add_param(ctype="float *", cname="grad_b")
    kernel.add_param(ctype="const float *", cname="rho")
    kernel.add_param(ctype="float *", cname="grad_rho")
    kernel.add_param(ctype="const float *", cname="grad_spike_seq")
    kernel.add_param(ctype="const float *", cname="theta0")
    kernel.add_param(ctype="float *", cname="grad_theta0")
    kernel.add_param(ctype="const float *", cname="grad_v_seq")
    kernel.add_param(ctype="float *", cname="grad_v_init")
    kernel.add_param(ctype="float *", cname="grad_a_init")
    kernel.add_param(ctype="float *", cname="grad_x_seq")
    kernel.add_param(ctype="const float *", cname="h_seq")
    kernel.add_param(ctype="const float &", cname="v_reset")
    kernel.add_param(ctype="const float *", cname="v_v_seq")
    kernel.add_param(ctype="const float *", cname="a_seq")
    kernel.add_param(ctype="const float *", cname="x_seq")

    kernel.pre_core = f"""
                const int c = index % channels;
                const float decay_c = decay[c];
                const float theta0_c = theta0[c];
                const float b_c = b[c];
                const float rho_c = rho[c];
                float grad_h = 0.0f;
                float grad_a = 0.0f;
                float grad_decay_local = 0.0f;
                float grad_theta0_local = 0.0f;
                float grad_b_local = 0.0f;
                float grad_rho_local = 0.0f;
                const float surrogate_alpha = {float(alpha):.9f}f;
    """

    reset_spike_grad = "0.0f" if detach_reset else "grad_v_before_reset * (v_reset - h)"
    adapt_spike_grad = "0.0f" if detach_adapt else "grad_a"
    kernel.core = f"""
                    const float h = h_seq[t];
                    const float a_prev = a_seq[t];
                    const float theta = theta0_c + b_c * a_prev;
                    const float over_th = h - theta;
                    const float spike = over_th >= 0.0f ? 1.0f : 0.0f;

                    const float z = surrogate_alpha * over_th;
                    const float exp_term = expf(-fabsf(z));
                    const float sigmoid_z = z >= 0.0f
                        ? 1.0f / (1.0f + exp_term)
                        : exp_term / (1.0f + exp_term);
                    const float grad_s_to_h = surrogate_alpha * sigmoid_z * (1.0f - sigmoid_z);

                    // dL/dV[t+1] (membrane carry from the future + direct membrane-readout grad)
                    grad_h = grad_h * (1.0f - decay_c) + grad_v_seq[t];
                    const float grad_v_before_reset = grad_h;

                    // total dL/ds_t : direct output + reset path + adaptation path
                    const float reset_spike_grad = {reset_spike_grad};
                    const float adapt_spike_grad = {adapt_spike_grad};
                    const float grad_to_spike = grad_spike_seq[t] + reset_spike_grad + adapt_spike_grad;

                    // threshold gradient at step t (theta_t = theta0_c + b_c * a_prev)
                    const float grad_theta_t = - grad_to_spike * grad_s_to_h;
                    grad_theta0_local += grad_theta_t;
                    grad_b_local += grad_theta_t * a_prev;
                    grad_rho_local += grad_a * a_prev;   // dA[t+1]/drho = a_prev, uses incoming grad_a

                    // dL/dh_t  (through s_t and through the direct reset term)
                    const float grad_h_new = grad_to_spike * grad_s_to_h
                                           + grad_v_before_reset * (1.0f - spike);

                    // new adaptation adjoint dL/da_t = grad_theta_t * b_c + grad_a * rho_c
                    grad_a = grad_theta_t * b_c + grad_a * rho_c;

                    // membrane parameter / input grads
                    const float v_prev = v_v_seq[t];
                    grad_decay_local += (x_seq[t] - (v_prev - v_reset)) * grad_h_new;
                    grad_x_seq[t] = grad_h_new * decay_c;

                    grad_h = grad_h_new;
    """
    kernel.post_core = """
                grad_v_init[index] = grad_h * (1.0f - decay_c);
                grad_a_init[index] = grad_a;
                atomicAdd(grad_decay + c, grad_decay_local);
                atomicAdd(grad_theta0 + c, grad_theta0_local);
                atomicAdd(grad_b + c, grad_b_local);
                atomicAdd(grad_rho + c, grad_rho_local);
    """
    return kernel


# --------------------------------------------------------------------------- #
# autograd.Function
# --------------------------------------------------------------------------- #
class _ChannelWiseALIFATGF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_seq, v_init, a_init, decay, theta0, b, rho,
                v_reset, channels, forward_kernel, backward_kernel):
        _require_cupy()
        if not x_seq.is_cuda:
            raise RuntimeError("The fused channel-wise ALIF kernel requires a CUDA tensor.")
        if x_seq.dtype != torch.float32:
            raise TypeError(
                f"CUPYChannelWiseALIFNode supports float32 only, got {x_seq.dtype}. "
                "Disable autocast around the SNN or use float32 inputs."
            )
        if x_seq.ndim != 2:
            raise ValueError(f"Expected flattened [T, N] input, got {tuple(x_seq.shape)}")
        if v_init.ndim != 1 or v_init.numel() != x_seq.shape[1]:
            raise ValueError("v_init must be a vector with N elements.")
        if a_init.numel() != x_seq.shape[1]:
            raise ValueError("a_init must be a vector with N elements.")
        for name, t in (("decay", decay), ("theta0", theta0), ("b", b), ("rho", rho)):
            if t.numel() != channels:
                raise ValueError(f"{name} must contain one value per channel (C={channels}).")
        if x_seq.shape[1] % channels != 0:
            raise ValueError(f"Flattened neuron count N={x_seq.shape[1]} is not divisible by C={channels}.")

        x_seq = x_seq.contiguous()
        v_init = v_init.contiguous()
        a_init = a_init.contiguous()
        decay = decay.contiguous()
        theta0 = theta0.contiguous()
        b = b.contiguous()
        rho = rho.contiguous()
        T, N = x_seq.shape
        h_seq = torch.empty_like(x_seq)
        spike_seq = torch.empty_like(x_seq)
        v_v_seq = torch.empty((T + 1, N), device=x_seq.device, dtype=x_seq.dtype)
        a_seq = torch.empty((T + 1, N), device=x_seq.device, dtype=x_seq.dtype)
        v_v_seq[0].copy_(v_init)
        a_seq[0].copy_(a_init)

        py_dict = {
            "N": int(N),
            "channels": int(channels),
            "decay": decay,
            "b": b,
            "rho": rho,
            "h_seq": h_seq,
            "numel": int(T * N),
            "spike_seq": spike_seq,
            "theta0": theta0,
            "v_reset": float(v_reset),
            "v_v_seq": v_v_seq,
            "a_seq": a_seq,
            "x_seq": x_seq,
        }
        neuron_kernel.scalar_to_cupy(py_dict)          # int/float -> cupy.ndarray
        threads = configure.cuda_threads
        blocks = cuda_utils.cal_blocks(N, threads)
        forward_kernel((blocks,), (threads,), py_dict)

        ctx.save_for_backward(x_seq, h_seq, v_v_seq, a_seq, decay, theta0, b, rho)
        # Store the already-converted cupy arrays (not raw Python scalars).
        # Backward will insert them directly into py_dict; set_contiguous only
        # accepts torch.Tensor / cupy.ndarray — Python int/float raises TypeError.
        ctx.N = py_dict["N"]
        ctx.numel = py_dict["numel"]
        ctx.channels = py_dict["channels"]
        ctx.v_reset = py_dict["v_reset"]
        ctx.blocks = blocks
        ctx.threads = threads
        ctx.backward_kernel = backward_kernel
        return spike_seq, v_v_seq[1:]

    @staticmethod
    def backward(ctx, grad_spike_seq, grad_v_seq):
        x_seq, h_seq, v_v_seq, a_seq, decay, theta0, b, rho = ctx.saved_tensors
        if grad_spike_seq is None:
            grad_spike_seq = torch.zeros_like(x_seq)
        else:
            grad_spike_seq = grad_spike_seq.contiguous()
        if grad_v_seq is None:
            grad_v_seq = torch.zeros_like(x_seq)
        else:
            grad_v_seq = grad_v_seq.contiguous()

        grad_x_seq = torch.empty_like(x_seq)
        grad_v_init = torch.empty_like(v_v_seq[0])
        grad_a_init = torch.empty_like(a_seq[0])
        grad_decay = torch.zeros_like(decay, dtype=torch.float32)
        grad_theta0 = torch.zeros_like(theta0, dtype=torch.float32)
        grad_b = torch.zeros_like(b, dtype=torch.float32)
        grad_rho = torch.zeros_like(rho, dtype=torch.float32)

        py_dict = {
            "N": ctx.N,
            "channels": ctx.channels,
            "decay": decay,
            "grad_decay": grad_decay,
            "b": b,
            "grad_b": grad_b,
            "rho": rho,
            "grad_rho": grad_rho,
            "grad_spike_seq": grad_spike_seq,
            "theta0": theta0,
            "grad_theta0": grad_theta0,
            "grad_v_seq": grad_v_seq,
            "grad_v_init": grad_v_init,
            "grad_a_init": grad_a_init,
            "grad_x_seq": grad_x_seq,
            "h_seq": h_seq,
            "numel": ctx.numel,
            "v_reset": ctx.v_reset,
            "v_v_seq": v_v_seq,
            "a_seq": a_seq,
            "x_seq": x_seq,
        }
        ctx.backward_kernel((ctx.blocks,), (ctx.threads,), py_dict)
        # match forward arg order: x_seq, v_init, a_init, decay, theta0, b, rho, <non-tensor x4>
        return (grad_x_seq, grad_v_init, grad_a_init, grad_decay, grad_theta0,
                grad_b, grad_rho, None, None, None, None)


# --------------------------------------------------------------------------- #
# Module
# --------------------------------------------------------------------------- #
class CUPYChannelWiseALIFNode(base.MemoryModule):
    """Channel-wise adaptive-threshold LIF with fused CuPy forward + backward.

    API-compatible with ``alif_torch.ChannelWiseALIFTorch`` so the two can be
    swapped; the torch version is the autograd ground-truth used by the tests.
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
        self.backend = "cupy"

        init_w = _init_w_from_tau(init_tau)
        w_init = torch.full((self.num_channels,), init_w, dtype=torch.float32)
        # learn_tau=True  -> PLIF/ALIF (parametric, learnable membrane time constant)
        # learn_tau=False -> LIF        (fixed membrane time constant)
        if learn_tau:
            self.w = nn.Parameter(w_init)
        else:
            self.register_buffer("w", w_init)

        theta_init = torch.full((self.num_channels,), float(v_threshold), dtype=torch.float32)
        if learn_threshold:
            self.theta0 = nn.Parameter(theta_init)
        else:
            self.register_buffer("theta0", theta_init)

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
            # Non-adaptive control: b = rho = 0 so the kernel reduces to PLIF.
            self.register_buffer("w_rho", torch.full((self.num_channels,), -30.0, dtype=torch.float32))
            self.register_buffer("b", torch.zeros(self.num_channels, dtype=torch.float32))

        self.register_memory("v", self.v_reset)
        self.register_memory("a", 0.0)

        self.forward_kernel = _make_forward_kernel()
        self.backward_kernel = _make_backward_kernel(
            alpha=float(self.surrogate_function.alpha),
            detach_reset=self.detach_reset,
            detach_adapt=self.detach_adapt,
        )

    # ---- derived quantities ----
    @property
    def decay_c(self) -> torch.Tensor:
        return torch.sigmoid(self.w)

    @property
    def tau_c(self) -> torch.Tensor:
        return self.decay_c.reciprocal()

    @property
    def rho_c(self) -> torch.Tensor:
        return torch.sigmoid(self.w_rho)

    @property
    def supported_backends(self):
        return ("cupy",)

    def _init_state(self, x0: torch.Tensor, name: str, reset_value: float) -> torch.Tensor:
        mem = getattr(self, name)
        if isinstance(mem, float):
            return torch.full_like(x0, mem)
        if mem.shape != x0.shape:
            return torch.full_like(x0, reset_value)
        return mem.to(device=x0.device, dtype=x0.dtype)

    def multi_step_forward(
        self, x_seq: torch.Tensor, return_v: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if x_seq.ndim != 3:
            raise ValueError(f"Expected [T, B, C], got {tuple(x_seq.shape)}")
        if x_seq.shape[-1] != self.num_channels:
            raise ValueError(f"Expected C={self.num_channels} channels, got C={x_seq.shape[-1]}.")
        if x_seq.dtype != torch.float32:
            x_seq = x_seq.float()

        v_init = self._init_state(x_seq[0], "v", self.v_reset)
        a_init = self._init_state(x_seq[0], "a", 0.0)

        decay = self.decay_c
        rho = self.rho_c
        spike_flat, v_seq_flat = _ChannelWiseALIFATGF.apply(
            x_seq.flatten(1),
            v_init.flatten(),
            a_init.flatten(),
            decay,
            self.theta0,
            self.b,
            rho,
            self.v_reset,
            self.num_channels,
            self.forward_kernel,
            self.backward_kernel,
        )
        spike_seq = spike_flat.view_as(x_seq)
        # Detached carry across independent mini-batches (cheap safety even if a
        # caller forgets functional.reset_net).
        self.v = v_seq_flat[-1].view(x_seq.shape[1:]).detach()
        self.a = 0.0

        if return_v:
            v_seq = v_seq_flat.view(x_seq.shape[0], x_seq.shape[1], x_seq.shape[2])
            return spike_seq, v_seq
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
