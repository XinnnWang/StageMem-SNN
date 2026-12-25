"""Unified architecture, energy and batch-size-1 inference measurements."""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn

E_MAC_PJ = 4.6
E_AC_PJ = 0.9


def reset_model_state(model: nn.Module) -> None:
    for module in model.modules():
        reset = getattr(module, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass


def trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def model_size_kb(model: nn.Module) -> float:
    """State-dict tensor storage (parameters plus persistent buffers), in KiB."""
    nbytes = 0
    for value in model.state_dict().values():
        if torch.is_tensor(value):
            nbytes += value.numel() * value.element_size()
    return float(nbytes / 1024.0)


@torch.no_grad()
def profile_macs(model: nn.Module, example: torch.Tensor) -> int:
    """Count per-sample MACs using real forward output shapes."""
    total = 0
    handles = []

    def conv_hook(module: nn.Module, inputs, output):
        nonlocal total
        out = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(out):
            return
        batch = max(int(out.shape[0]), 1)
        if isinstance(module, nn.Conv1d):
            kernel_ops = (
                module.in_channels // module.groups) * module.kernel_size[0]
        else:
            kernel_ops = (
                module.in_channels // module.groups
                * module.kernel_size[0] * module.kernel_size[1])
        total += int(out.numel() // batch) * int(kernel_ops)

    def linear_hook(module: nn.Linear, inputs, output):
        nonlocal total
        out = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(out):
            return
        batch = max(int(out.shape[0]), 1) if out.ndim else 1
        total += int(out.numel() // batch) * int(module.in_features)

    def attention_hook(module: nn.Module, inputs, output):
        nonlocal total
        if not inputs or not torch.is_tensor(inputs[0]):
            return
        query = inputs[0]
        if query.ndim != 3:
            return
        key_value = (
            inputs[1] if len(inputs) > 1 and torch.is_tensor(inputs[1])
            else query)
        n_query = int(query.shape[1])
        n_key = int(key_value.shape[1])
        embedding = int(getattr(module, "emb_size", query.shape[2]))
        # QK^T and attention-value products. Projection linears are hooked above.
        total += 2 * n_query * n_key * embedding

    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif module.__class__.__name__ in {"MultiHeadAttention", "CrossAttention"}:
            handles.append(module.register_forward_hook(attention_hook))

    was_training = model.training
    model.eval()
    reset_model_state(model)
    _ = model(example)
    reset_model_state(model)
    if was_training:
        model.train()
    for handle in handles:
        handle.remove()
    return int(total)


@torch.no_grad()
def benchmark_batch1(model: nn.Module, example: torch.Tensor,
                     warmup: int = 5, repeats: int = 20) -> dict[str, float]:
    warmup = max(0, int(warmup))
    repeats = max(1, int(repeats))
    was_training = model.training
    model.eval()
    device = example.device

    for _ in range(warmup):
        reset_model_state(model)
        _ = model(example)
    reset_model_state(model)

    peak_vram_mb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(repeats):
            reset_model_state(model)
            _ = model(example)
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_event.elapsed_time(end_event))
        peak_vram_mb = float(
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    else:
        start = time.perf_counter()
        for _ in range(repeats):
            reset_model_state(model)
            _ = model(example)
        elapsed_ms = float((time.perf_counter() - start) * 1000.0)

    reset_model_state(model)
    if was_training:
        model.train()
    latency = elapsed_ms / repeats
    return {
        "latency_batch1_ms": latency,
        "throughput_samples_s": (
            float(1000.0 / latency) if latency > 0 else float("inf")),
        "peak_vram_mb": peak_vram_mb,
    }


@torch.no_grad()
def collect_model_metrics(model: nn.Module, example: torch.Tensor,
                          warmup: int = 5, repeats: int = 20) -> dict[str, Any]:
    if example.ndim < 1 or int(example.shape[0]) != 1:
        raise ValueError(
            "collect_model_metrics requires a batch-size-1 example tensor.")
    was_training = model.training
    model.eval()
    reset_model_state(model)
    macs = profile_macs(model, example)
    reset_model_state(model)
    _ = model(example)
    firing_tensor = getattr(model, "_last_spike_rate", None)
    if firing_tensor is None:
        firing_rate = float("nan")
        potential_acs = 0
        effective_acs = 0.0
    else:
        firing_rate = float(firing_tensor.detach().float().cpu())
        potential_acs = int(getattr(model, "_last_potential_acs", 0))
        effective_acs = float(potential_acs * firing_rate)
    reset_model_state(model)
    timing = benchmark_batch1(
        model, example, warmup=warmup, repeats=repeats)
    energy_pj = E_MAC_PJ * macs + E_AC_PJ * effective_acs
    result = {
        "trainable_parameters": trainable_parameters(model),
        "model_size_kb": model_size_kb(model),
        "macs": int(macs),
        "potential_acs": int(potential_acs),
        "effective_acs": float(effective_acs),
        "average_firing_rate": firing_rate,
        "energy_45nm_pj": float(energy_pj),
        "energy_45nm_uj": float(energy_pj / 1e6),
        **timing,
    }
    if was_training:
        model.train()
    return result


def apply_measured_firing_rate(
        metrics: dict[str, Any], firing_rate: float) -> dict[str, Any]:
    """Replace the probe firing rate with the full evaluation-set mean."""
    result = dict(metrics)
    rate = float(firing_rate)
    if math.isfinite(rate):
        effective = float(result.get("potential_acs", 0)) * rate
        result["average_firing_rate"] = rate
        result["effective_acs"] = effective
        energy = (
            E_MAC_PJ * float(result.get("macs", 0))
            + E_AC_PJ * effective)
    else:
        result["average_firing_rate"] = float("nan")
        result["effective_acs"] = 0.0
        energy = E_MAC_PJ * float(result.get("macs", 0))
    result["energy_45nm_pj"] = energy
    result["energy_45nm_uj"] = energy / 1e6
    return result
