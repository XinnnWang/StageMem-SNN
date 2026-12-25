#!/usr/bin/env python3
"""Leave-one-subject-out evaluation for StageMem.

* one target subject is held out at a time;
* source ``train`` folders form the training set;
* source ``validate`` folders form the early-stopping validation set;
* only the target subject's ``test`` folder is evaluated;
* optional similarity weighting uses target-test signals without target labels;
* EA is fitted independently per subject without labels;
* stage 1 uses source-subject validation early stopping with strict improvement;
* LOSO Stage 2 is disabled to avoid source-domain overfitting after model selection;
* optional target AdaBN and deterministic TTA use target signals but never target labels.

The target labels are used only after prediction to compute metrics. Repeated
seeds are averaged within each target subject first; between-subject summaries
therefore use the target subject, not the subject-seed run, as the independent
statistical unit.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

import cv5
from experiment_profiles import get_best_config, normalize_profile_dataset
from tools.model_metrics import collect_model_metrics, apply_measured_firing_rate
from tools.domain_generalization import (
    DomainBalancedBatchSampler,
    ExactDomainBatchSampler,
    run_domain_generalization_epoch,
    static_model_metrics,
)


def base_args_from_cv5(overrides: dict):
    ns = cv5.build_arg_parser().parse_args([])
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


@dataclass
class SubjectSplits:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    source_cov: np.ndarray | None = None
    target_cov: np.ndarray | None = None


@dataclass
class LosoRun:
    model: str
    target_subject: int
    seed: int
    accuracy: float
    balanced_accuracy: float
    kappa: float
    f1_macro: float
    best_source_val_accuracy: float
    best_source_val_pooled_accuracy: float
    best_source_val_std: float
    best_source_val_worst: float
    best_source_val_score: float
    best_epoch: int
    stage2_epochs: int
    train_seconds: float
    n_source_train: int
    n_source_val: int
    n_target_test: int
    params: int
    trainable_parameters: int
    model_size_kb: float
    macs: int
    potential_acs: int
    effective_acs: float
    average_firing_rate: float
    energy_45nm_pJ: float
    energy_45nm_uJ: float
    latency_batch1_ms: float
    throughput_samples_s: float
    peak_vram_mb: float
    firing_rate: float
    ea: bool
    val_selection: str
    balanced_sampling: bool
    source_weighting: str
    source_weights_json: str
    source_distances_json: str
    augmentation: bool
    domain_generalization: bool
    dg_objective: str
    dg_vrex_weight: float
    dg_coral_weight: float
    dg_warmup_epochs: int
    dg_ramp_epochs: int
    exact_domain_batches: bool
    domain_samples_per_batch: int
    effective_batch_size: int
    val_metric: str
    checkpoint_strategy: str = "best"
    selected_checkpoint: str = "best"
    selected_checkpoint_val_score: float = float("nan")
    selected_checkpoint_epoch: int = -1
    raw_best_epoch: int = -1
    raw_best_val_score: float = float("nan")
    topk_checkpoints: int = 0
    topk_epochs_json: str = "[]"
    topk_val_score: float = float("nan")
    ema_decay: float = float("nan")
    ema_best_epoch: int = -1
    ema_val_score: float = float("nan")
    checkpoint_candidates_json: str = "{}"
    target_adabn: bool = False
    target_adabn_strength: float = 0.0
    target_adabn_bn_layers: int = 0
    target_adabn_batches: int = 0
    tta: bool = False
    tta_views: int = 1
    tta_time_shifts_json: str = "[]"
    tta_amplitude_scales_json: str = "[]"


def load_split(data_dir: Path, split: str, subject: int) -> tuple[np.ndarray, np.ndarray]:
    x_path = data_dir / split / f"data_id{subject}.npy"
    y_path = data_dir / split / f"label_id{subject}.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing {split} arrays for S{subject}: {x_path} / {y_path}. "
            "Run preprocess.py first."
        )
    x = np.load(x_path, allow_pickle=True).astype(np.float32)
    y = np.load(y_path, allow_pickle=True).astype(np.int64).reshape(-1)
    if len(x) != len(y):
        raise ValueError(f"S{subject} {split}: data/label mismatch {len(x)} != {len(y)}.")
    if x.ndim != 3:
        raise ValueError(f"LOSO expects [N,C,T], got S{subject} {split} {x.shape}.")
    return x, y


def covariance_matrix(x: np.ndarray, shrinkage: float = 1e-4) -> np.ndarray:
    """Regularised mean trial covariance for ``[N,C,T]`` EEG trials."""
    if not 0.0 <= shrinkage < 1.0:
        raise ValueError("EA shrinkage must be in [0, 1).")
    if x.ndim != 3:
        raise ValueError(f"Covariance expects [N,C,T], got {x.shape}")
    covariance = np.einsum("nct,ndt->cd", x, x, optimize=True) / max(len(x), 1)
    covariance = 0.5 * (covariance + covariance.T)
    scale = float(np.trace(covariance) / covariance.shape[0])
    covariance = (1.0 - shrinkage) * covariance + shrinkage * scale * np.eye(
        covariance.shape[0], dtype=covariance.dtype
    )
    return covariance.astype(np.float64)


def _inverse_sqrt(covariance: np.ndarray, eigen_floor: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(covariance.astype(np.float64))
    floor = max(float(values.max()) * eigen_floor, np.finfo(np.float64).eps)
    values = np.maximum(values, floor)
    return ((vectors * (values ** -0.5)) @ vectors.T).astype(np.float32)


def ea_matrix(x: np.ndarray, shrinkage: float = 1e-4,
              eigen_floor: float = 1e-7) -> np.ndarray:
    """Return a regularised Euclidean-alignment matrix."""
    covariance = covariance_matrix(x, shrinkage)
    return _inverse_sqrt(covariance, eigen_floor)


def log_covariance(covariance: np.ndarray, eigen_floor: float = 1e-7) -> np.ndarray:
    """Trace-normalised matrix logarithm for label-free source similarity."""
    covariance = 0.5 * (covariance + covariance.T)
    covariance = covariance / max(float(np.trace(covariance)), np.finfo(float).eps)
    values, vectors = np.linalg.eigh(covariance)
    floor = max(float(values.max()) * eigen_floor, np.finfo(np.float64).eps)
    values = np.maximum(values, floor)
    return (vectors * np.log(values)) @ vectors.T


def covariance_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Log-Euclidean distance between trace-normalised covariances."""
    left_log = log_covariance(left)
    right_log = log_covariance(right)
    return float(np.linalg.norm(left_log - right_log, ord="fro"))


def apply_ea(x: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if x.ndim == 3 and matrix.ndim == 2:
        return np.einsum("cd,ndt->nct", matrix, x, optimize=True).astype(np.float32)
    raise ValueError(f"EA shape mismatch: data={x.shape}, matrix={matrix.shape}")


def align_subject(splits: SubjectSplits, enabled: bool,
                  shrinkage: float) -> SubjectSplits:
    if not enabled:
        return splits
    # Source train and validation share one subject-specific transform; target
    # test has its own label-free transform.
    train_val = np.concatenate([splits.train_x, splits.val_x], axis=0)
    train_val_ea = apply_ea(train_val, ea_matrix(train_val, shrinkage))
    n_train = len(splits.train_x)
    test_ea = apply_ea(splits.test_x, ea_matrix(splits.test_x, shrinkage))
    return SubjectSplits(
        train_val_ea[:n_train], splits.train_y,
        train_val_ea[n_train:], splits.val_y,
        test_ea, splits.test_y,
        source_cov=splits.source_cov,
        target_cov=splits.target_cov,
    )


def load_all_subjects(data_dir: Path, subjects: list[int], ea: bool,
                      shrinkage: float, args) -> dict[int, SubjectSplits]:
    result = {}
    for subject in subjects:
        train_x, train_y = load_split(data_dir, "train", subject)
        val_x, val_y = load_split(data_dir, "validate", subject)
        test_x, test_y = load_split(data_dir, "test", subject)
        if any(array.ndim != 3 for array in (train_x, val_x, test_x)):
            raise ValueError(f"StageMem expects [N,C,T] arrays; got S{subject}.")
        source_cov = covariance_matrix(np.concatenate([train_x, val_x], axis=0), shrinkage)
        target_cov = covariance_matrix(test_x, shrinkage)
        result[subject] = align_subject(
            SubjectSplits(train_x, train_y, val_x, val_y, test_x, test_y,
                          source_cov=source_cov, target_cov=target_cov),
            enabled=ea,
            shrinkage=shrinkage,
        )
    return result


class AugmentedArrayDataset(Dataset):
    """Training-only lightweight EEG augmentation; labels and model are unchanged."""

    def __init__(self, x: np.ndarray, y: np.ndarray, args, domain_ids: np.ndarray | None = None):
        self.x = x.astype(np.float32, copy=False)
        self.y = y.astype(np.int64, copy=False)
        self.args = args
        self.domain_ids = (
            None if domain_ids is None
            else np.asarray(domain_ids, dtype=np.int64).reshape(-1)
        )
        if self.domain_ids is not None and len(self.domain_ids) != len(self.y):
            raise ValueError("domain_ids and labels must have the same length.")

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, index: int):
        signal_tensor = torch.from_numpy(self.x[index]).clone()
        if not self.args.augment:
            item = (signal_tensor, int(self.y[index]))
            if self.domain_ids is not None:
                item = (*item, int(self.domain_ids[index]))
            return item
        probability = min(max(float(self.args.aug_probability), 0.0), 1.0)
        time_dim = -1 if signal_tensor.ndim == 2 else -2

        max_shift = max(int(self.args.aug_time_shift), 0)
        if max_shift > 0 and float(torch.rand(())) < probability:
            shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
            if shift != 0:
                signal_tensor = torch.roll(signal_tensor, shifts=shift, dims=time_dim)
                zero_slice = [slice(None)] * signal_tensor.ndim
                zero_slice[time_dim] = slice(0, shift) if shift > 0 else slice(shift, None)
                signal_tensor[tuple(zero_slice)] = 0

        amplitude = max(float(self.args.aug_amplitude), 0.0)
        if amplitude > 0 and float(torch.rand(())) < probability:
            scale = 1.0 + (2.0 * torch.rand(()) - 1.0) * amplitude
            signal_tensor = signal_tensor * scale

        noise_ratio = max(float(self.args.aug_noise_std), 0.0)
        if noise_ratio > 0 and float(torch.rand(())) < probability:
            signal_tensor = signal_tensor + (
                torch.randn_like(signal_tensor)
                * signal_tensor.std().clamp_min(1e-6)
                * noise_ratio
            )

        time_length = int(signal_tensor.shape[time_dim])
        mask_width = min(max(int(self.args.aug_time_mask), 0), time_length)
        if mask_width > 0 and float(torch.rand(())) < probability:
            start = int(torch.randint(0, time_length - mask_width + 1, (1,)).item())
            mask_slice = [slice(None)] * signal_tensor.ndim
            mask_slice[time_dim] = slice(start, start + mask_width)
            signal_tensor[tuple(mask_slice)] = 0

        channel_probability = min(max(float(self.args.aug_channel_drop), 0.0), 1.0)
        if (channel_probability > 0 and signal_tensor.shape[0] > 1
                and float(torch.rand(())) < probability):
            keep = torch.rand(signal_tensor.shape[0]) >= channel_probability
            if not bool(keep.any()):
                keep[int(torch.randint(0, signal_tensor.shape[0], (1,)).item())] = True
            mask_shape = (signal_tensor.shape[0],) + (1,) * (signal_tensor.ndim - 1)
            signal_tensor = signal_tensor * keep.to(signal_tensor.dtype).reshape(mask_shape)
        item = (signal_tensor, int(self.y[index]))
        if self.domain_ids is not None:
            item = (*item, int(self.domain_ids[index]))
        return item


class SourceWeightedBatchSampler(Sampler[list[int]]):
    """Draw fixed-size batches by source subject, with uniform or similarity weights."""

    def __init__(self, subject_ids: np.ndarray, batch_size: int,
                 subject_weights: dict[int, float], seed: int, drop_last: bool = True):
        self.subject_ids = np.asarray(subject_ids, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.subjects = sorted(int(s) for s in np.unique(self.subject_ids))
        self.positions = {
            subject: torch.as_tensor(np.flatnonzero(self.subject_ids == subject), dtype=torch.long)
            for subject in self.subjects
        }
        probabilities = np.asarray([subject_weights.get(s, 0.0) for s in self.subjects], dtype=float)
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0:
            raise ValueError("Source sampling weights must contain a positive finite value.")
        self.probabilities = torch.as_tensor(probabilities / probabilities.sum(), dtype=torch.double)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.subject_ids) // self.batch_size
        return int(np.ceil(len(self.subject_ids) / self.batch_size))

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 10007)
        uniform = bool(torch.allclose(
            self.probabilities,
            torch.full_like(self.probabilities, 1.0 / len(self.subjects)),
        ))
        for batch_index in range(len(self)):
            current_size = self.batch_size
            if not self.drop_last and batch_index == len(self) - 1:
                current_size = len(self.subject_ids) - batch_index * self.batch_size
            if uniform:
                # Exact round-robin subject balance across the epoch.
                subject_slots = [
                    (batch_index * self.batch_size + slot) % len(self.subjects)
                    for slot in range(current_size)
                ]
                permutation = torch.randperm(current_size, generator=generator).tolist()
                subject_slots = [subject_slots[i] for i in permutation]
            else:
                subject_slots = torch.multinomial(
                    self.probabilities, current_size, replacement=True, generator=generator
                ).tolist()
            batch = []
            for subject_slot in subject_slots:
                pool = self.positions[self.subjects[subject_slot]]
                choice = int(torch.randint(0, len(pool), (1,), generator=generator).item())
                batch.append(int(pool[choice]))
            yield batch


def make_training_loader(x: np.ndarray, y: np.ndarray, subject_ids: np.ndarray,
                         subject_weights: dict[int, float], args, seed: int):
    return_domains = bool(args.dg)
    dataset = AugmentedArrayDataset(
        x, y, args, domain_ids=subject_ids if return_domains else None
    )
    if args.dg and args.exact_domain_batches:
        sampler = ExactDomainBatchSampler(
            subject_ids,
            samples_per_domain=args.domain_samples_per_batch,
            seed=seed,
            steps_per_epoch=args.steps_per_epoch,
        )
        return (
            DataLoader(dataset, batch_sampler=sampler),
            sampler,
            sampler.effective_batch_size,
        )
    if args.dg:
        sampler = DomainBalancedBatchSampler(
            subject_ids, args.batch_size, seed=seed, drop_last=True
        )
        return DataLoader(dataset, batch_sampler=sampler), sampler, args.batch_size
    use_subject_sampler = bool(args.balanced_sampling or args.source_weighting == "similarity")
    if not use_subject_sampler:
        return (
            DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True),
            None,
            args.batch_size,
        )
    sampler = SourceWeightedBatchSampler(
        subject_ids, args.batch_size, subject_weights, seed=seed, drop_last=True
    )
    return DataLoader(dataset, batch_sampler=sampler), sampler, args.batch_size


def parse_int_csv(value: str) -> list[int]:
    values: list[int] = []
    for token in str(value).replace(";", ",").split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    return list(dict.fromkeys(values))


def parse_float_csv(value: str) -> list[float]:
    values: list[float] = []
    for token in str(value).replace(";", ",").split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return list(dict.fromkeys(values))


def build_tta_views(enabled: bool, time_shifts: list[int],
                    amplitude_scales: list[float]) -> list[tuple[int, float]]:
    """Build deterministic single-model views without a Cartesian explosion."""
    views: list[tuple[int, float]] = [(0, 1.0)]
    if not enabled:
        return views
    for shift in time_shifts:
        candidate = (int(shift), 1.0)
        if shift != 0 and candidate not in views:
            views.append(candidate)
    for scale in amplitude_scales:
        candidate = (0, float(scale))
        if abs(float(scale) - 1.0) > 1e-12 and candidate not in views:
            views.append(candidate)
    return views


def _transform_tta_batch(xb: torch.Tensor, shift: int,
                         amplitude_scale: float) -> torch.Tensor:
    transformed = xb
    time_dim = -1 if transformed.ndim == 3 else -2
    if int(shift) != 0:
        transformed = torch.roll(transformed, shifts=int(shift), dims=time_dim).clone()
        zero_slice = [slice(None)] * transformed.ndim
        zero_slice[time_dim] = (
            slice(0, int(shift)) if int(shift) > 0 else slice(int(shift), None)
        )
        transformed[tuple(zero_slice)] = 0
    if abs(float(amplitude_scale) - 1.0) > 1e-12:
        transformed = transformed * float(amplitude_scale)
    return transformed


@torch.no_grad()
def adapt_batchnorm_to_target(
    net: nn.Module,
    x: np.ndarray,
    batch_size: int,
    device: torch.device,
    strength: float = 0.5,
    max_batches: int = 0,
) -> dict:
    """Blend source BN statistics with exact label-free target statistics.

    The model stays in evaluation mode. Forward pre-hooks collect the input of
    every running-stat BatchNorm layer, so dropout and other training-only
    behaviour are never activated. No target labels, gradients, or parameter
    updates are used.
    """
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("target AdaBN strength must be in [0, 1].")
    modules = [
        (name, module)
        for name, module in net.named_modules()
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        and module.track_running_stats
        and module.running_mean is not None
        and module.running_var is not None
    ]
    if not modules or strength == 0.0:
        return {
            "enabled": False,
            "strength": strength,
            "bn_layers": len(modules),
            "batches": 0,
            "samples": 0,
        }

    accumulators = {
        name: {
            "sum": torch.zeros(module.num_features, dtype=torch.float64),
            "sq_sum": torch.zeros(module.num_features, dtype=torch.float64),
            "count": 0,
        }
        for name, module in modules
    }
    handles = []

    def make_hook(name: str):
        def hook(_module, inputs):
            values = inputs[0].detach()
            if values.ndim < 2:
                raise RuntimeError(f"BatchNorm input for {name} must be at least 2-D.")
            reduce_dims = (0, *range(2, values.ndim))
            count = 1
            for dim in reduce_dims:
                count *= int(values.shape[dim])
            values64 = values.to(dtype=torch.float64)
            accumulators[name]["sum"] += values64.sum(dim=reduce_dims).cpu()
            accumulators[name]["sq_sum"] += values64.square().sum(dim=reduce_dims).cpu()
            accumulators[name]["count"] += int(count)
        return hook

    for name, module in modules:
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    loader = DataLoader(
        cv5.ArrayDataset(x, np.zeros(len(x), dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    batches = 0
    samples = 0
    net.eval()
    try:
        for xb, _ in loader:
            if int(max_batches) > 0 and batches >= int(max_batches):
                break
            xb = xb.to(device, non_blocking=True)
            net(xb)
            samples += int(xb.shape[0])
            batches += 1
            cv5.reset_spiking_state(net)
    finally:
        for handle in handles:
            handle.remove()

    if batches == 0:
        raise RuntimeError("target AdaBN received no target batches.")

    for name, module in modules:
        stats = accumulators[name]
        count = int(stats["count"])
        if count <= 0:
            raise RuntimeError(f"No target statistics were collected for BatchNorm layer {name}.")
        target_mean = stats["sum"] / float(count)
        target_var = stats["sq_sum"] / float(count) - target_mean.square()
        target_var.clamp_(min=max(float(module.eps), 1e-12))
        source_mean = module.running_mean.detach().cpu().to(torch.float64)
        source_var = module.running_var.detach().cpu().to(torch.float64)
        blended_mean = (1.0 - strength) * source_mean + strength * target_mean
        blended_var = (1.0 - strength) * source_var + strength * target_var
        module.running_mean.copy_(
            blended_mean.to(device=module.running_mean.device, dtype=module.running_mean.dtype)
        )
        module.running_var.copy_(
            blended_var.to(device=module.running_var.device, dtype=module.running_var.dtype)
        )

    net.eval()
    return {
        "enabled": True,
        "strength": strength,
        "bn_layers": len(modules),
        "batches": batches,
        "samples": samples,
    }


@torch.no_grad()
def predict_logits(net: nn.Module, x: np.ndarray, y: np.ndarray,
                   batch_size: int, device: torch.device,
                   tta_views: list[tuple[int, float]] | None = None
                   ) -> tuple[np.ndarray, float]:
    loader = DataLoader(cv5.ArrayDataset(x, y), batch_size=batch_size, shuffle=False)
    views = tta_views or [(0, 1.0)]
    logits = []
    rate_sum, rate_weight = 0.0, 0
    net.eval()
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        view_logits = []
        for shift, amplitude_scale in views:
            transformed = _transform_tta_batch(xb, shift, amplitude_scale)
            output = net(transformed)
            view_logits.append(output.detach())
            rate = getattr(net, "_last_spike_rate", None)
            if rate is not None:
                batch_weight = int(xb.shape[0])
                rate_sum += float(rate.detach().cpu()) * batch_weight
                rate_weight += batch_weight
            cv5.reset_spiking_state(net)
        logits.append(torch.stack(view_logits, dim=0).mean(dim=0).cpu().numpy())
    mean_rate = (
        float(rate_sum / rate_weight)
        if rate_weight > 0 else float("nan"))
    return np.concatenate(logits, axis=0), mean_rate


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prediction = logits.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "kappa": float(cohen_kappa_score(labels, prediction)),
        "f1_macro": float(f1_score(labels, prediction, average="macro", zero_division=0)),
    }


def source_similarity_weights(splits: dict[int, SubjectSplits], target: int, args):
    sources = [s for s in sorted(splits) if s != target]
    target_cov = splits[target].target_cov
    distances = {
        subject: covariance_distance(splits[subject].source_cov, target_cov)
        for subject in sources
    }
    selected = list(sources)
    if args.source_top_k > 0:
        selected = sorted(sources, key=distances.get)[:min(args.source_top_k, len(sources))]
    if args.source_weighting == "similarity":
        temperature = max(float(args.source_temperature), 1e-8)
        logits = np.asarray([-distances[s] / temperature for s in selected], dtype=np.float64)
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
    else:
        probabilities = np.full(len(selected), 1.0 / len(selected), dtype=np.float64)
    weights = {subject: float(weight) for subject, weight in zip(selected, probabilities)}
    return selected, weights, distances


def clone_state_dict(model: nn.Module, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Clone a model state without retaining autograd history."""
    return {
        key: value.detach().to(device=device).clone()
        for key, value in model.state_dict().items()
    }


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average floating checkpoint tensors; keep discrete buffers from rank 1."""
    if not states:
        raise ValueError("At least one checkpoint is required for averaging.")
    keys = list(states[0])
    if any(list(state) != keys for state in states[1:]):
        raise ValueError("All checkpoint state_dict objects must have identical keys.")
    averaged: dict[str, torch.Tensor] = {}
    for key in keys:
        reference = states[0][key]
        if torch.is_floating_point(reference) or torch.is_complex(reference):
            accumulation_dtype = (
                torch.complex128 if torch.is_complex(reference) else torch.float64
            )
            total = reference.to(dtype=accumulation_dtype).clone()
            for state in states[1:]:
                total.add_(state[key].to(dtype=accumulation_dtype))
            averaged[key] = (total / float(len(states))).to(dtype=reference.dtype)
        else:
            averaged[key] = reference.clone()
    return averaged


class TopKCheckpointTracker:
    """Keep the K highest source-validation checkpoints on CPU."""

    def __init__(self, k: int):
        self.k = max(int(k), 1)
        self.entries: list[dict] = []

    def add(self, score: float, model: nn.Module, epoch: int, validation: dict) -> None:
        score = float(score)
        epoch = int(epoch)
        if len(self.entries) >= self.k:
            worst = self.entries[-1]
            if score < worst["score"] or (
                score == worst["score"] and epoch >= worst["epoch"]
            ):
                return
        entry = {
            "score": score,
            "epoch": epoch,
            "state": clone_state_dict(model, device="cpu"),
            "validation": validation,
        }
        self.entries.append(entry)
        self.entries.sort(key=lambda item: (-item["score"], item["epoch"]))
        del self.entries[self.k:]

    @property
    def epochs(self) -> list[int]:
        return [int(entry["epoch"]) for entry in self.entries]

    def averaged_state(self) -> dict[str, torch.Tensor]:
        return average_state_dicts([entry["state"] for entry in self.entries])


class ModelEMA:
    """Per-optimizer-step exponential moving average of model state."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        if not 0.0 < self.decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1).")
        self.shadow = clone_state_dict(model, device=next(model.parameters()).device)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        current = model.state_dict()
        one_minus_decay = 1.0 - self.decay
        for key, shadow_value in self.shadow.items():
            value = current[key].detach()
            if torch.is_floating_point(shadow_value) or torch.is_complex(shadow_value):
                shadow_value.mul_(self.decay).add_(value, alpha=one_minus_decay)
            else:
                shadow_value.copy_(value)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


def evaluate_checkpoint_state(
    net: nn.Module,
    state: dict[str, torch.Tensor],
    splits: dict[int, SubjectSplits],
    sources: list[int],
    loss_fn,
    args,
) -> dict:
    """Evaluate a candidate on source validation while restoring training state."""
    backup = clone_state_dict(net, device=args.torch_device)
    net.load_state_dict(
        {key: value.to(args.torch_device) for key, value in state.items()}, strict=True
    )
    validation = evaluate_source_subjects(net, splits, sources, loss_fn, args)
    net.load_state_dict(backup, strict=True)
    return validation


def source_arrays(splits: dict[int, SubjectSplits], sources: list[int]):
    x_train = np.concatenate([splits[s].train_x for s in sources], axis=0)
    y_train = np.concatenate([splits[s].train_y for s in sources], axis=0)
    x_val = np.concatenate([splits[s].val_x for s in sources], axis=0)
    y_val = np.concatenate([splits[s].val_y for s in sources], axis=0)
    train_subject_ids = np.concatenate([
        np.full(len(splits[s].train_y), s, dtype=np.int64) for s in sources
    ])
    val_subject_ids = np.concatenate([
        np.full(len(splits[s].val_y), s, dtype=np.int64) for s in sources
    ])
    return x_train, y_train, train_subject_ids, x_val, y_val, val_subject_ids


@torch.no_grad()
def evaluate_source_subjects(net: nn.Module, splits: dict[int, SubjectSplits],
                             sources: list[int], loss_fn, args) -> dict:
    accuracies = {}
    counts = {}
    for subject in sources:
        loader = DataLoader(
            cv5.ArrayDataset(splits[subject].val_x, splits[subject].val_y),
            batch_size=args.batch_size, shuffle=False, drop_last=False,
        )
        result = cv5.evaluate(net, loader, loss_fn, args.torch_device)
        if args.val_metric == "accuracy":
            value = float(result["accuracy"])
        elif args.val_metric == "balanced_accuracy":
            value = float(result["balanced_accuracy"])
        else:
            raise ValueError(f"Unknown LOSO val_metric: {args.val_metric}")
        accuracies[subject] = value
        counts[subject] = int(len(splits[subject].val_y))
    values = np.asarray(list(accuracies.values()), dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    worst = float(values.min())
    pooled = float(sum(accuracies[s] * counts[s] for s in sources) / sum(counts.values()))
    if args.val_selection == "mean":
        score = mean
    elif args.val_selection == "mean_std":
        score = mean - float(args.val_std_penalty) * std
    else:
        raise ValueError(
            "LOSO checkpoint selection only supports mean or mean_std; "
            f"got {args.val_selection!r}."
        )
    return {
        "score": float(score), "pooled": pooled, "mean": mean,
        "std": std, "worst": worst, "by_subject": accuracies,
    }


def train_one_target(args, splits: dict[int, SubjectSplits], target: int,
                     seed: int) -> tuple[LosoRun, np.ndarray, np.ndarray]:
    sources, source_weights, source_distances = source_similarity_weights(splits, target, args)
    x_train, y_train, train_subject_ids, x_val, y_val, val_subject_ids = source_arrays(
        splits, sources
    )
    x_test, y_test = splits[target].test_x, splits[target].test_y
    n_classes = cv5.dataset_num_classes(args.dataset)

    cv5.seed_everything(seed + target * 1009, deterministic=not args.nondeterministic)
    net = cv5.build_model(args, x_train.shape[1], n_classes, x_train.shape[2])
    if args.csp_init and args.model == "stagemem" and hasattr(net, "encode_C"):
        from tools.csp_init import csp_init_encode_C
        csp_init_encode_C(net.encode_C, x_train, y_train, freeze=args.csp_freeze)
    train_loader, train_sampler, effective_batch_size = make_training_loader(
        x_train, y_train, train_subject_ids, source_weights, args,
        seed=seed + target * 1009,
    )
    optimizer = cv5.make_optimizer(args, net)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(args.torch_device)
    stopper = cv5.EarlyStopping(
        patience=args.patience, min_delta=args.early_stopping_min_delta
    )
    scheduler = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epoch, 1), eta_min=args.min_lr
        )

    freeze_names = {name for name, _ in net.named_parameters()
                    if name in {"neuron.b", "neuron.w_rho"}}
    warmup = args.alif_warmup_epochs if not args.alif_fixed_adapt else 0
    best_validation = None
    use_topk = args.checkpoint_strategy in {"topk", "auto"}
    use_ema = args.checkpoint_strategy in {"ema", "auto"}
    topk_tracker = TopKCheckpointTracker(args.topk_checkpoints) if use_topk else None
    ema = ModelEMA(net, args.ema_decay) if use_ema else None
    ema_stopper = (
        cv5.EarlyStopping(patience=args.patience, min_delta=0.0, enabled=False)
        if use_ema else None
    )
    ema_best_validation = None
    started = time.time()
    for epoch in range(1, args.epoch + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if args.dg:
            dg_stats = run_domain_generalization_epoch(
                net, train_loader, optimizer, loss_fn, args.torch_device,
                epoch=epoch,
                vrex_weight=args.dg_vrex_weight,
                coral_weight=args.dg_coral_weight,
                warmup_epochs=args.dg_warmup_epochs,
                ramp_epochs=args.dg_ramp_epochs,
                objective=args.dg_objective,
                grad_clip=args.grad_clip,
                freeze_params=freeze_names if epoch <= warmup else None,
                args_ref=args,
                reset_state=cv5.reset_spiking_state,
                domain_weights=(
                    source_weights if args.source_weighting == "similarity" else None
                ),
                post_step_callback=(ema.update if ema is not None else None),
            )
            train_acc = dg_stats.accuracy
        else:
            _, train_acc = cv5.run_epoch(
                net, train_loader, optimizer, loss_fn, args.torch_device,
                grad_clip=args.grad_clip,
                freeze_params=freeze_names if epoch <= warmup else None,
                args_ref=args,
                post_step_callback=(ema.update if ema is not None else None),
            )
            dg_stats = None
        validation = evaluate_source_subjects(net, splits, sources, loss_fn, args)
        stopper.step(validation["score"], net, epoch)
        if stopper.best_epoch == epoch:
            best_validation = validation
        if topk_tracker is not None:
            topk_tracker.add(validation["score"], net, epoch, validation)
        if ema is not None and (epoch == 1 or epoch % args.ema_eval_interval == 0):
            raw_epoch_state = clone_state_dict(net, device=args.torch_device)
            ema.copy_to(net)
            ema_validation = evaluate_source_subjects(
                net, splits, sources, loss_fn, args
            )
            ema_stopper.step(ema_validation["score"], net, epoch)
            if ema_stopper.best_epoch == epoch:
                ema_best_validation = ema_validation
            net.load_state_dict(raw_epoch_state, strict=True)
        if args.verbose and (epoch == 1 or epoch % args.log_every == 0):
            dg_note = (
                f" dg_erm={dg_stats.erm:.4f} dg_vrex={dg_stats.vrex:.5f} "
                f"dg_coral={dg_stats.coral:.5f}"
                if dg_stats is not None else ""
            )
            print(
                f"[LOSO-EA S{target:02d} seed={seed}] epoch={epoch:04d} "
                f"train={train_acc:.4f} val_mean={validation['mean']:.4f} "
                f"val_std={validation['std']:.4f} val_score={validation['score']:.4f}"
                f"{dg_note}"
            )
        if scheduler is not None:
            scheduler.step()
        if stopper.stop:
            break
    if stopper.best_state is None:
        raise RuntimeError("Stage 1 did not store a validation checkpoint.")
    if best_validation is None:
        raise RuntimeError("Stage 1 did not store source-subject validation diagnostics.")

    candidates = [{
        "name": "best",
        "state": stopper.best_state,
        "validation": best_validation,
        "epoch": int(stopper.best_epoch),
    }]
    topk_validation = None
    if topk_tracker is not None and topk_tracker.entries:
        topk_state = topk_tracker.averaged_state()
        topk_validation = evaluate_checkpoint_state(
            net, topk_state, splits, sources, loss_fn, args
        )
        candidates.append({
            "name": "topk_average",
            "state": topk_state,
            "validation": topk_validation,
            "epoch": int(topk_tracker.entries[0]["epoch"]),
        })
    if ema_stopper is not None and ema_stopper.best_state is not None:
        if ema_best_validation is None:
            raise RuntimeError("EMA checkpoint exists without validation diagnostics.")
        candidates.append({
            "name": "ema",
            "state": ema_stopper.best_state,
            "validation": ema_best_validation,
            "epoch": int(ema_stopper.best_epoch),
        })

    if args.checkpoint_strategy == "best":
        selected = candidates[0]
    elif args.checkpoint_strategy == "topk":
        selected = next(item for item in candidates if item["name"] == "topk_average")
    elif args.checkpoint_strategy == "ema":
        selected = next(item for item in candidates if item["name"] == "ema")
    else:
        selected = max(candidates, key=lambda item: item["validation"]["score"])
    best_validation = selected["validation"]
    net.load_state_dict(
        {key: value.to(args.torch_device) for key, value in selected["state"].items()},
        strict=True,
    )

    # LOSO Stage 2 is intentionally disabled. The validation-selected Stage-1
    # checkpoint is evaluated directly on the untouched target subject.
    stage2_used = 0

    calibration_x = np.concatenate([x_train, x_val], axis=0)
    calibration_y = np.concatenate([y_train, y_val], axis=0)
    calibration_loader = DataLoader(
        cv5.ArrayDataset(calibration_x, calibration_y),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )
    cv5.prepare_model_for_final_evaluation(
        net, calibration_loader, args.torch_device
    )

    target_adabn_metadata = {
        "enabled": False, "strength": 0.0, "bn_layers": 0, "batches": 0, "samples": 0
    }
    if args.target_adabn:
        target_adabn_metadata = adapt_batchnorm_to_target(
            net, x_test, args.batch_size, args.torch_device,
            strength=args.target_adabn_strength,
            max_batches=args.target_adabn_max_batches,
        )
        if args.verbose:
            print(
                f"[LOSO-EA S{target:02d} seed={seed}] target AdaBN "
                f"layers={target_adabn_metadata['bn_layers']} "
                f"batches={target_adabn_metadata['batches']} "
                f"strength={target_adabn_metadata['strength']:.2f}"
            )

    tta_views = build_tta_views(
        args.tta, args.tta_time_shifts_list, args.tta_amplitude_scales_list
    )
    logits, test_firing_rate = predict_logits(
        net, x_test, y_test, args.batch_size, args.torch_device,
        tta_views=tta_views,
    )
    hardware = (
        static_model_metrics(net)
        if args.skip_benchmark
        else collect_model_metrics(
            net, torch.from_numpy(x_test[:1]).to(
                args.torch_device, dtype=torch.float32),
            warmup=getattr(args, "benchmark_warmup", 5),
            repeats=getattr(args, "benchmark_repeats", 20),
        )
    )
    hardware = apply_measured_firing_rate(hardware, test_firing_rate)
    firing_rate = float(hardware["average_firing_rate"])
    metrics = metrics_from_logits(logits, y_test)
    row = LosoRun(
        model=str(args.model),
        target_subject=target,
        seed=seed,
        accuracy=metrics["accuracy"],
        balanced_accuracy=metrics["balanced_accuracy"],
        kappa=metrics["kappa"],
        f1_macro=metrics["f1_macro"],
        best_source_val_accuracy=float(best_validation["mean"]),
        best_source_val_pooled_accuracy=float(best_validation["pooled"]),
        best_source_val_std=float(best_validation["std"]),
        best_source_val_worst=float(best_validation["worst"]),
        best_source_val_score=float(best_validation["score"]),
        best_epoch=int(selected["epoch"]),
        stage2_epochs=stage2_used,
        train_seconds=time.time() - started,
        n_source_train=len(y_train),
        n_source_val=len(y_val),
        n_target_test=len(y_test),
        params=int(hardware["trainable_parameters"]),
        trainable_parameters=int(hardware["trainable_parameters"]),
        model_size_kb=float(hardware["model_size_kb"]),
        macs=int(hardware["macs"]),
        potential_acs=int(hardware["potential_acs"]),
        effective_acs=float(hardware["effective_acs"]),
        average_firing_rate=firing_rate,
        energy_45nm_pJ=float(hardware["energy_45nm_pj"]),
        energy_45nm_uJ=float(hardware["energy_45nm_uj"]),
        latency_batch1_ms=float(hardware["latency_batch1_ms"]),
        throughput_samples_s=float(hardware["throughput_samples_s"]),
        peak_vram_mb=float(hardware["peak_vram_mb"]),
        firing_rate=firing_rate,
        ea=bool(args.ea),
        val_selection=str(args.val_selection),
        balanced_sampling=bool(args.balanced_sampling),
        source_weighting=str(args.source_weighting),
        source_weights_json=json.dumps(source_weights, sort_keys=True),
        source_distances_json=json.dumps(source_distances, sort_keys=True),
        augmentation=bool(args.augment),
        domain_generalization=bool(args.dg),
        dg_objective=str(args.dg_objective),
        dg_vrex_weight=float(args.dg_vrex_weight),
        dg_coral_weight=float(args.dg_coral_weight),
        dg_warmup_epochs=int(args.dg_warmup_epochs),
        dg_ramp_epochs=int(args.dg_ramp_epochs),
        exact_domain_batches=bool(args.exact_domain_batches),
        domain_samples_per_batch=int(args.domain_samples_per_batch),
        effective_batch_size=int(effective_batch_size),
        val_metric=str(args.val_metric),
        checkpoint_strategy=str(args.checkpoint_strategy),
        selected_checkpoint=str(selected["name"]),
        selected_checkpoint_val_score=float(selected["validation"]["score"]),
        selected_checkpoint_epoch=int(selected["epoch"]),
        raw_best_epoch=int(stopper.best_epoch),
        raw_best_val_score=float(stopper.best),
        topk_checkpoints=(len(topk_tracker.entries) if topk_tracker is not None else 0),
        topk_epochs_json=json.dumps(
            topk_tracker.epochs if topk_tracker is not None else []
        ),
        topk_val_score=(
            float(topk_validation["score"])
            if topk_validation is not None else float("nan")
        ),
        ema_decay=(float(args.ema_decay) if ema is not None else float("nan")),
        ema_best_epoch=(
            int(ema_stopper.best_epoch)
            if ema_stopper is not None and ema_stopper.best_state is not None else -1
        ),
        ema_val_score=(
            float(ema_best_validation["score"])
            if ema_best_validation is not None else float("nan")
        ),
        checkpoint_candidates_json=json.dumps({
            item["name"]: {
                "score": float(item["validation"]["score"]),
                "epoch": int(item["epoch"]),
            }
            for item in candidates
        }, sort_keys=True),
        target_adabn=bool(args.target_adabn),
        target_adabn_strength=float(args.target_adabn_strength if args.target_adabn else 0.0),
        target_adabn_bn_layers=int(target_adabn_metadata["bn_layers"]),
        target_adabn_batches=int(target_adabn_metadata["batches"]),
        tta=bool(args.tta),
        tta_views=int(len(tta_views)),
        tta_time_shifts_json=json.dumps(args.tta_time_shifts_list),
        tta_amplitude_scales_json=json.dumps(args.tta_amplitude_scales_list),
    )
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row, logits, y_test


def subject_level_rows(rows: list[LosoRun]) -> list[dict]:
    """Average repeated seeds within each target subject.

    These rows are the independent observations used for between-subject
    mean/std/SEM. Raw subject-seed rows remain available only as repeated-run
    diagnostics and are never counted as independent samples.
    """
    metrics = ["accuracy", "balanced_accuracy", "kappa", "f1_macro"]
    result = []
    for target in sorted({row.target_subject for row in rows}):
        group = [row for row in rows if row.target_subject == target]
        item = {"target_subject": int(target), "n_seeds": int(len(group))}
        for metric in metrics:
            values = np.asarray([getattr(row, metric) for row in group], dtype=float)
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_seed_std"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        result.append(item)
    return result


def _summary_stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "sem": float(std / np.sqrt(array.size)) if array.size else float("nan"),
        "n": int(array.size),
    }


def aggregate(rows: list[LosoRun], ensemble_rows: list[dict],
              per_target_rows: list[dict]) -> dict:
    metrics = ["accuracy", "balanced_accuracy", "kappa", "f1_macro"]
    subject_statistics = {
        metric: _summary_stats(
            [row[f"{metric}_mean"] for row in per_target_rows]
        )
        for metric in metrics
    }
    ensemble_statistics = {
        metric: _summary_stats([row[metric] for row in ensemble_rows])
        for metric in metrics
    }
    run_level_descriptive = {
        metric: float(np.mean([getattr(row, metric) for row in rows]))
        for metric in metrics
    }
    by_seed = {}
    for seed in sorted({row.seed for row in rows}):
        group = [row for row in rows if row.seed == seed]
        by_seed[str(seed)] = {
            metric: float(np.mean([getattr(row, metric) for row in group]))
            for metric in metrics
        }
    by_target = {
        str(row["target_subject"]): {
            metric: row[f"{metric}_mean"] for metric in metrics
        }
        for row in per_target_rows
    }

    hardware_names = [
        "params", "trainable_parameters", "model_size_kb", "macs",
        "potential_acs", "effective_acs", "average_firing_rate",
        "energy_45nm_pJ", "energy_45nm_uJ", "latency_batch1_ms",
        "throughput_samples_s", "peak_vram_mb",
    ]
    hardware_mean = {}
    for name in hardware_names:
        target_means = []
        for target in sorted({row.target_subject for row in rows}):
            values = np.asarray(
                [getattr(row, name) for row in rows if row.target_subject == target],
                dtype=float,
            )
            finite = values[np.isfinite(values)]
            if finite.size:
                target_means.append(float(finite.mean()))
        hardware_mean[name] = (
            float(np.mean(target_means)) if target_means else float("nan")
        )
    return {
        "statistical_unit": "target_subject",
        "n_independent_target_subjects": int(len(per_target_rows)),
        "seed_handling": "average seeds within each target subject before between-subject statistics",
        "subject_level": subject_statistics,
        "ensemble_subject_level": ensemble_statistics,
        "by_target_seed_mean": by_target,
        "by_seed_descriptive_only": by_seed,
        "run_level_descriptive_mean_only": run_level_descriptive,
        "hardware_subject_level_mean": hardware_mean,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="StageMem LOSO evaluation with Euclidean alignment."
    )
    parser.add_argument("--dataset", default="bciiv2a")
    parser.add_argument("--model", choices=cv5.MODEL_CHOICES, default="stagemem")
    parser.add_argument(
        "--readout",
        choices=["mean", "phase_only", "membrane_only", "phase_membrane"],
        default="phase_membrane",
        help="StageMem readout; exposed so LOSO ablations use the same runner.",
    )
    parser.add_argument("--subjects", default="1-9")
    parser.add_argument(
        "--seeds", "--seed", dest="seeds", default=None,
        help=("Defaults to seed 2025 to reproduce the packaged best-result runs. "
              "For formal multi-seed statistics, pass 2025,2026,2027."),
    )
    parser.add_argument("--ea", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ea_shrinkage", type=float, default=1e-4)
    parser.add_argument("--phase_k", "--phase_folds", dest="phase_k", type=int, default=None)
    parser.add_argument(
        "--beta", type=float, default=None,
        help="Dataset-profile default unless explicitly overridden. Used by models exposing beta.",
    )
    parser.add_argument("--epoch", "--epochs", dest="epoch", type=int, default=None)
    parser.add_argument(
        "--stage2_epoch", type=int, choices=[0], default=0,
        help="LOSO Stage 2 is disabled; only --stage2_epoch 0 is accepted.",
    )
    # Kept as no-op compatibility options for older launch commands.
    parser.add_argument("--stage2_lr", type=float, default=1e-4)
    parser.add_argument(
        "--stage2_stop_rule", choices=["baseline", "fixed"], default="fixed",
        help="Compatibility option; ignored because LOSO Stage 2 is disabled.",
    )
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument(
        "--val_selection", choices=["mean", "mean_std"],
        default=None,
        help=("Source-subject checkpoint criterion. 'mean' treats source subjects "
              "equally; 'mean_std' additionally penalises cross-subject dispersion."),
    )
    parser.add_argument(
        "--val_std_penalty", type=float, default=None,
        help="Penalty in mean_std score: mean accuracy - penalty * subject std.",
    )
    parser.add_argument(
        "--dg", action=argparse.BooleanOptionalAction, default=None,
        help="Enable the parameter-free source-domain generalization objective.",
    )
    parser.add_argument(
        "--dg_objective", choices=["erm", "vrex", "coral", "vrex_coral"],
        default="vrex_coral",
    )
    parser.add_argument("--dg_vrex_weight", type=float, default=None)
    parser.add_argument("--dg_coral_weight", type=float, default=None)
    parser.add_argument("--dg_warmup_epochs", type=int, default=None)
    parser.add_argument("--dg_ramp_epochs", type=int, default=None)
    parser.add_argument(
        "--generalization_preset", choices=["v2", "stable_vrex_coral"],
        default="stable_vrex_coral",
        help=("stable_vrex_coral keeps VREx+CORAL+augmentation but uses exact "
              "eight-samples-per-source batches; v2 reproduces the legacy sampler."),
    )
    parser.add_argument(
        "--exact_domain_batches", action=argparse.BooleanOptionalAction, default=None,
        help="Use an exact number of examples from every source subject per step.",
    )
    parser.add_argument("--domain_samples_per_batch", type=int, default=None)
    parser.add_argument(
        "--steps_per_epoch", type=int, default=0,
        help="0 derives steps from source-set size and effective batch size.",
    )
    parser.add_argument(
        "--val_metric", choices=["accuracy", "balanced_accuracy"],
        default="balanced_accuracy",
    )
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument(
        "--balanced_sampling", action=argparse.BooleanOptionalAction, default=False,
        help="Draw source-subject-balanced training batches without changing the model.",
    )
    parser.add_argument(
        "--source_weighting", choices=["uniform", "similarity"], default=None,
        help="Uniform subjects or label-free covariance-similarity source weighting.",
    )
    parser.add_argument("--source_temperature", type=float, default=None)
    parser.add_argument(
        "--source_top_k", type=int, default=0,
        help="Use only the K covariance-nearest source subjects; 0 keeps all sources.",
    )
    parser.add_argument(
        "--checkpoint_strategy", choices=["best", "topk", "ema", "auto"],
        default=None,
        help=("Final source-validation-only checkpoint policy. 'auto' compares "
              "the raw best, Top-K average, and best EMA without target labels."),
    )
    parser.add_argument("--topk_checkpoints", type=int, default=3)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument(
        "--ema_eval_interval", type=int, default=1,
        help="Evaluate the EMA candidate on source validation every N epochs.",
    )
    parser.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=None,
        help="Enable lightweight training-only EEG augmentation.",
    )
    parser.add_argument("--aug_time_shift", type=int, default=None)
    parser.add_argument("--aug_probability", type=float, default=None)
    parser.add_argument("--aug_amplitude", type=float, default=None)
    parser.add_argument("--aug_noise_std", type=float, default=None)
    parser.add_argument("--aug_time_mask", type=int, default=None)
    parser.add_argument("--aug_channel_drop", type=float, default=None)
    parser.add_argument(
        "--target_adabn", action=argparse.BooleanOptionalAction, default=None,
        help=("Blend source BatchNorm running statistics with exact label-free "
              "statistics from the held-out target signals before prediction."),
    )
    parser.add_argument(
        "--target_adabn_strength", type=float, default=0.5,
        help="Target-stat blend strength in [0,1]; 0 keeps source BN, 1 replaces it.",
    )
    parser.add_argument(
        "--target_adabn_max_batches", type=int, default=0,
        help="Maximum unlabeled target batches for AdaBN; 0 uses the full target set.",
    )
    parser.add_argument(
        "--tta", action=argparse.BooleanOptionalAction, default=None,
        help="Average deterministic single-model logits over mild label-preserving views.",
    )
    parser.add_argument(
        "--tta_time_shifts", default="-12,12",
        help="Comma-separated nonzero sample shifts; original input is always included.",
    )
    parser.add_argument(
        "--tta_amplitude_scales", default="0.97,1.03",
        help="Comma-separated amplitude scales; original input is always included.",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--alif_backend", choices=["cupy", "torch"], default="cupy"
    )
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--result_dir", default="./results_loso_ea")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--benchmark_warmup", type=int, default=5)
    parser.add_argument("--benchmark_repeats", type=int, default=20)
    parser.add_argument("--skip_benchmark", action="store_true")
    return parser.parse_args()


def apply_best_loso_defaults(args):
    """Fill dataset-specific defaults that reproduce the packaged best runs.

    Explicit command-line values are preserved.
    """
    dataset = normalize_profile_dataset(args.dataset)
    stagemem = str(args.model).lower() == "stagemem"
    is_2a = dataset == "bciiv2a"

    defaults = {
        "seeds": "2025",
        "val_selection": "mean_std" if stagemem else "mean",
        "val_std_penalty": (0.5 if is_2a else 0.25) if stagemem else 0.5,
        "dg_vrex_weight": 0.1,
        "dg_coral_weight": 0.01,
        "dg_warmup_epochs": 20,
        "dg_ramp_epochs": 80,
        "source_weighting": "similarity" if (stagemem and is_2a) else "uniform",
        "source_temperature": 2.0 if (stagemem and is_2a) else 1.0,
        "checkpoint_strategy": "auto" if stagemem else "best",
        "target_adabn": bool(stagemem),
        "tta": bool(stagemem),
    }
    augmentation = (
        {
            "aug_probability": 0.30,
            "aug_time_shift": 12,
            "aug_amplitude": 0.05,
            "aug_noise_std": 0.005,
            "aug_time_mask": 25,
            "aug_channel_drop": 0.02,
        }
        if is_2a
        else {
            "aug_probability": 0.50,
            "aug_time_shift": 25,
            "aug_amplitude": 0.10,
            "aug_noise_std": 0.01,
            "aug_time_mask": 50,
            "aug_channel_drop": 0.05,
        }
    )
    defaults.update(augmentation)
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def parse_stage2_values(args) -> list[int]:
    if int(args.stage2_epoch) != 0:
        raise ValueError("LOSO Stage 2 is disabled; use --stage2_epoch 0.")
    return [0]


def run_configuration(cli_args, ns, splits: dict[int, SubjectSplits],
                      stage2_epoch: int) -> tuple[Path, dict]:
    ns.stage2_epoch = int(stage2_epoch)
    rows: list[LosoRun] = []
    logits_by_target: dict[int, list[np.ndarray]] = {s: [] for s in ns.subjects_list}
    labels_by_target: dict[int, np.ndarray] = {}
    for seed in ns.seeds_list:
        for target in ns.subjects_list:
            print(
                f"[LOSO-EA] model={ns.model} dataset={ns.dataset} target=S{target:02d} seed={seed} "
                f"stage2={ns.stage2_epoch}"
            )
            row, logits, target_labels = train_one_target(ns, splits, target, seed)
            rows.append(row)
            logits_by_target[target].append(logits)
            labels_by_target[target] = target_labels
            print(
                f"  acc={row.accuracy * 100:.2f}% kappa={row.kappa:.3f} "
                f"val_mean={row.best_source_val_accuracy * 100:.2f}% "
                f"val_score={row.best_source_val_score:.4f} "
                f"checkpoint={row.selected_checkpoint}@{row.selected_checkpoint_epoch}"
            )

    ensemble_rows = []
    for target in ns.subjects_list:
        ensemble_logits = np.mean(np.stack(logits_by_target[target], axis=0), axis=0)
        metrics = metrics_from_logits(ensemble_logits, labels_by_target[target])
        ensemble_rows.append({"target_subject": target, **metrics})

    output = Path(cli_args.result_dir) / (
        f"loso_ea_{ns.dataset}_{ns.model}_{'dg_' if ns.dg else ''}stage2off_"
        f"{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "loso_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    with (output / "loso_ensemble_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ensemble_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ensemble_rows)

    per_target_rows = subject_level_rows(rows)
    with (output / "loso_subject_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_target_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_target_rows)

    summary = aggregate(rows, ensemble_rows, per_target_rows)
    effective_args = {
        key: value for key, value in vars(ns).items()
        if key != "torch_device" and isinstance(value, (str, int, float, bool, list, type(None)))
    }
    payload = {
        "protocol": {
            "source_train": "selected non-target subjects' train folders",
            "source_validation": "separate selected non-target validate folders",
            "target_test": "target subject test folder only",
            "target_labels_used_for_training_or_selection": False,
            "ea": bool(ns.ea),
            "ea_fit": "per-subject; source train+validate and target test separately",
            "validation_selection": ns.val_selection,
            "validation_pooled_accuracy": "diagnostic only; never used for checkpoint selection",
            "early_stopping_improvement": "strict >",
            "statistical_unit": "target subject; seeds are repeated measurements",
            "alignment_input": "broadband subject-wise EEG",
            "balanced_sampling": bool(ns.balanced_sampling),
            "source_weighting": ns.source_weighting,
            "source_similarity": "log-Euclidean distance of label-free raw covariance",
            "target_test_signals_used_for_source_weighting": bool(
                ns.source_weighting == "similarity"
            ),
            "source_similarity_temperature": ns.source_temperature,
            "source_similarity_top_k": ns.source_top_k,
            "checkpoint_selection": {
                "strategy": ns.checkpoint_strategy,
                "topk_checkpoints": ns.topk_checkpoints,
                "ema_decay": ns.ema_decay,
                "ema_eval_interval": ns.ema_eval_interval,
                "selection_data": "source validation only; target labels never used",
            },
            "augmentation": bool(ns.augment),
            "target_adaptation": {
                "target_adabn": bool(ns.target_adabn),
                "target_adabn_strength": float(ns.target_adabn_strength),
                "target_adabn_max_batches": int(ns.target_adabn_max_batches),
                "target_signals_used": bool(ns.target_adabn),
                "target_labels_used": False,
                "trainable_parameter_updates": 0,
            },
            "test_time_augmentation": {
                "enabled": bool(ns.tta),
                "time_shifts": list(ns.tta_time_shifts_list),
                "amplitude_scales": list(ns.tta_amplitude_scales_list),
                "aggregation": "mean logits from one trained model",
                "target_labels_used": False,
            },
            "domain_generalization": {
                "enabled": bool(ns.dg),
                "domains": "source subjects only",
                "objective": ns.dg_objective,
                "equal_domain_erm": bool(ns.source_weighting == "uniform"),
                "similarity_weighted_domain_objective": bool(
                    ns.source_weighting == "similarity"
                ),
                "vrex_weight": ns.dg_vrex_weight,
                "coral_weight": ns.dg_coral_weight,
                "warmup_epochs": ns.dg_warmup_epochs,
                "ramp_epochs": ns.dg_ramp_epochs,
                "exact_domain_batches": ns.exact_domain_batches,
                "samples_per_domain": ns.domain_samples_per_batch,
                "effective_batch_size": (
                    len(ns.subjects_list) - 1
                ) * ns.domain_samples_per_batch if ns.exact_domain_batches else ns.batch_size,
                "target_data_used_by_training_objective": bool(
                    ns.source_weighting == "similarity"
                ),
                "target_labels_used_by_training_objective": False,
                "extra_trainable_parameters": 0,
            },
            "stage2": "disabled; validation-selected Stage-1 checkpoint is evaluated directly",
            "stage2_epochs": 0,
            "post_training_conversion": "none",
            "seeds": ns.seeds_list,
            "ensemble": (
                "single seed; optional deterministic TTA averages views from the same model"
                if len(ns.seeds_list) == 1 else
                "mean target logits across fixed seeds; no label selection"
            ),
        },
        "cli_args": vars(cli_args),
        "effective_args": effective_args,
        "summary": summary,
        "seed_rows": [asdict(row) for row in rows],
        "subject_rows": per_target_rows,
        "ensemble_rows": ensemble_rows,
    }
    (output / "loso_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Artefacts: {output}")
    return output, summary


def main():
    args = apply_best_loso_defaults(parse_args())
    shared = {
        "dataset": args.dataset,
        "model": args.model,
        "subjects": args.subjects,
        "seeds": args.seeds,
        "readout": args.readout,
        "neuron": "alif",
        "temporal_enc": "original",
        "csp_init": args.model == "stagemem",
        "device": args.device,
        "alif_backend": args.alif_backend,
        "data_dir": args.data_dir,
        "beta": args.beta,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,
        "benchmark_warmup": args.benchmark_warmup,
        "benchmark_repeats": args.benchmark_repeats,
        "skip_benchmark": args.skip_benchmark,
    }
    dataset = str(args.dataset).lower()
    profile = get_best_config(dataset)
    shared["phase_k"] = (
        args.phase_k if args.phase_k is not None else profile.phase_k
    )
    shared["epoch"] = args.epoch if args.epoch is not None else profile.epoch
    if args.lr is None:
        args.lr = profile.learning_rate
        shared["lr"] = args.lr
    if args.patience is None:
        args.patience = profile.patience
        shared["patience"] = args.patience
    if args.batch_size is None:
        args.batch_size = profile.batch_size
        shared["batch_size"] = args.batch_size
    # LOSO Stage 2 is intentionally disabled independently of dataset profiles.
    args.stage2_epoch = 0
    if args.quick:
        shared.update(subjects="1-3", seeds="2025", epoch=30, patience=10)

    ns = base_args_from_cv5(shared)
    cv5.finalize_args(ns)
    cv5.setup_device(ns)
    if args.generalization_preset == "stable_vrex_coral":
        if args.dg is None:
            args.dg = str(args.model).lower() == "stagemem"
        if args.exact_domain_batches is None:
            args.exact_domain_batches = bool(args.dg)
        if args.domain_samples_per_batch is None:
            args.domain_samples_per_batch = (
                4 if normalize_profile_dataset(args.dataset) == "bciiv2a" else 8
            )
        if args.augment is None:
            args.augment = bool(args.dg and str(args.model).lower() == "stagemem")
        # LOSO has eight source subjects; weaker regularisation avoids
        # overwhelming equal-domain ERM while exact batches stabilise estimates.
    else:
        if args.exact_domain_batches is None:
            args.exact_domain_batches = False
        if args.domain_samples_per_batch is None:
            args.domain_samples_per_batch = 2
        if args.augment is None:
            args.augment = False
    if args.dg is None:
        args.dg = str(args.model).lower() == "stagemem"
    if args.dg:
        # Exact batches retain all selected source subjects. Similarity weights
        # are applied softly inside ERM/VREx/CORAL rather than by dropping domains.
        args.balanced_sampling = True
    for key in (
        "ea", "ea_shrinkage", "stage2_epoch", "stage2_lr",
        "stage2_stop_rule", "label_smoothing", "verbose",
        "val_selection", "val_std_penalty", "dg", "dg_objective",
        "dg_vrex_weight", "dg_coral_weight", "dg_warmup_epochs",
        "dg_ramp_epochs", "balanced_sampling",
        "generalization_preset", "exact_domain_batches",
        "domain_samples_per_batch", "steps_per_epoch",
        "val_metric", "early_stopping_min_delta",
        "source_weighting", "source_temperature", "source_top_k",
        "checkpoint_strategy", "topk_checkpoints", "ema_decay", "ema_eval_interval",
        "augment", "aug_probability", "aug_time_shift", "aug_amplitude", "aug_noise_std",
        "aug_time_mask", "aug_channel_drop",
        "target_adabn", "target_adabn_strength", "target_adabn_max_batches",
        "tta", "tta_time_shifts", "tta_amplitude_scales",
    ):
        setattr(ns, key, getattr(args, key))

    args.tta_time_shifts_list = parse_int_csv(args.tta_time_shifts)
    args.tta_amplitude_scales_list = parse_float_csv(args.tta_amplitude_scales)
    ns.tta_time_shifts_list = list(args.tta_time_shifts_list)
    ns.tta_amplitude_scales_list = list(args.tta_amplitude_scales_list)
    if args.target_adabn and str(args.model).lower() != "stagemem":
        raise ValueError("--target_adabn is available only for model=stagemem.")
    if not 0.0 <= args.target_adabn_strength <= 1.0:
        raise ValueError("--target_adabn_strength must be in [0, 1].")
    if args.target_adabn_max_batches < 0:
        raise ValueError("--target_adabn_max_batches must be >= 0.")
    if any(scale <= 0 for scale in args.tta_amplitude_scales_list):
        raise ValueError("All --tta_amplitude_scales values must be > 0.")

    if args.dg_vrex_weight < 0 or args.dg_coral_weight < 0:
        raise ValueError("DG weights must be >= 0.")
    if args.dg_warmup_epochs < 0 or args.dg_ramp_epochs < 0:
        raise ValueError("DG warmup/ramp epochs must be >= 0.")
    if args.domain_samples_per_batch < 2:
        raise ValueError("--domain_samples_per_batch must be >= 2 for CORAL.")
    if args.steps_per_epoch < 0:
        raise ValueError("--steps_per_epoch must be >= 0.")
    if args.early_stopping_min_delta < 0:
        raise ValueError("--early_stopping_min_delta must be >= 0.")
    if args.source_temperature <= 0:
        raise ValueError("--source_temperature must be > 0.")
    if args.source_top_k < 0:
        raise ValueError("--source_top_k must be >= 0.")
    if args.topk_checkpoints < 1:
        raise ValueError("--topk_checkpoints must be >= 1.")
    if not 0.0 < args.ema_decay < 1.0:
        raise ValueError("--ema_decay must be in (0, 1).")
    if args.ema_eval_interval < 1:
        raise ValueError("--ema_eval_interval must be >= 1.")
    stage2_values = parse_stage2_values(args)

    data_dir = Path(ns.data_dir) if ns.data_dir else cv5.default_processed_dir(
        ns.dataset, ns.model, ns.channels
    )
    splits = load_all_subjects(
        data_dir, ns.subjects_list, ea=ns.ea, shrinkage=ns.ea_shrinkage, args=ns
    )

    runs = [run_configuration(args, ns, splits, value) for value in stage2_values]



if __name__ == "__main__":
    main()
