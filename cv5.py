"""StageMem subject-wise stratified five-fold cross-validation runner.

This script trains and evaluates StageMem with a CSP-initialised spatial
encoder and joint stage-spike/membrane readout under one fixed CV protocol:

- Each subject is evaluated independently.
- All available preprocessed session/split arrays are pooled within that subject
  before CV; this is not the official BCI session hold-out protocol.
- Trials from different subjects are never mixed.
- For each subject, labels are split by StratifiedKFold(n_splits=5).
- For each fold, the training folds are further split into train/validation.
- Stage 1 retains the best validation checkpoint and supports early stopping.
- Optional Stage 2 fine-tunes that checkpoint on train+validation only; the test
  fold remains untouched until final evaluation.
- One or more explicit seeds can be supplied.

All defaults match the StageMem configuration, so the model can
be run with a minimal command line:

    python cv5.py --dataset bciiv2a
    python cv5.py --dataset bciiv2b

See README.md for the full parameter reference.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time
from typing import Iterable

import numpy as np
from sklearn.metrics import (

    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from spikingjelly.activation_based import functional
from tools import models
from tools.model_metrics import collect_model_metrics, apply_measured_firing_rate
from experiment_profiles import get_best_config
from preprocess import (
    normalize_dataset,
    normalize_channels,
    parse_subjects,
    dataset_num_classes,
    channel_names,
    output_dir,
)


MODEL_CHOICES = ["stagemem"]


def parse_seed_list(value: str) -> list[int]:
    seeds = []
    for token in str(value).replace(";", ",").split(","):
        token = token.strip()
        if token:
            seeds.append(int(token))
    seeds = list(dict.fromkeys(seeds))
    if not seeds:
        raise ValueError("--seeds must contain at least one integer.")
    return seeds


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32, copy=False)
        self.y = y.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


@dataclass
class FoldResult:
    dataset: str
    model: str
    subject: int
    seed: int
    fold: int
    n_train: int
    n_val: int
    n_test: int
    accuracy: float
    balanced_accuracy: float
    kappa: float
    f1_macro: float
    recall_macro: float
    best_val_acc: float
    best_epoch: int
    stage1_epochs: int
    stage2_epochs: int
    early_stopped: bool
    train_seconds: float
    params: int
    trainable_parameters: int = 0
    model_size_kb: float = 0.0
    macs: int = 0
    potential_acs: int = 0
    effective_acs: float = 0.0
    average_firing_rate: float = float("nan")
    energy_45nm_pJ: float = 0.0
    energy_45nm_uJ: float = 0.0
    latency_batch1_ms: float = float("nan")
    throughput_samples_s: float = float("nan")
    peak_vram_mb: float = 0.0
    selected_phase_k: int = -1   # phase_k actually used (Innovation 3 records the pick; -1 = n/a)
    firing_rate: float = float("nan")   # SNN sparsity: mean spikes/neuron/step on the test fold
    n_mac: int = 0
    n_ac_effective: float = float("nan")
    energy_pJ: float = float("nan")
    energy_uJ: float = float("nan")


class EarlyStopping:
    """Validation-checkpoint tracker using a strict improvement rule.

    Even when ``enabled`` is false, the best validation checkpoint is retained;
    only the early termination is disabled. This lets CV always evaluate a
    validation-selected Stage-1 checkpoint before the optional Stage 2.
    """

    def __init__(self, patience: int, min_delta: float = 0.0,
                 enabled: bool = True):
        if int(patience) < 1:
            raise ValueError("patience must be >= 1")
        if float(min_delta) < 0:
            raise ValueError("min_delta must be >= 0")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.enabled = bool(enabled)
        self.best = -float("inf")
        self.counter = 0
        self.best_state = None
        self.best_epoch = -1
        self.stop = False

    def step(self, value: float, model: torch.nn.Module, epoch: int) -> None:
        value = float(value)
        improved = self.best_state is None or value > self.best + self.min_delta
        if improved:
            self.best = value
            self.counter = 0
            self.best_epoch = int(epoch)
            self.best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            self.counter += 1
            if self.enabled and self.counter >= self.patience:
                self.stop = True


def default_processed_dir(dataset: str, model: str, channels: str) -> Path:
    """Return the preprocessing directory used by preprocess.py by default.

    The previous implementation accidentally called output_dir(dataset, channels),
    which made --dataset bciiv2a resolve to ./bciiv2a instead of
    ./data/bciiv2a/250Hz_7-35Hz_preprocess_eeg. Keep this helper aligned with
    preprocess.py / preprocess_for_filterbank.py so cv5.py can run without an
    explicit --data_dir.
    """
    dataset = normalize_dataset(dataset)
    # StageMem consumes the common 7--35 Hz preprocessed arrays.
    base = Path("data") / dataset / "250Hz_7-35Hz_preprocess_eeg"
    return output_dir(base, channels, dataset)


def _candidate_subject_dirs(root: Path) -> list[Path]:
    candidates = []
    for sub in ["train", "validate", "test"]:
        p = root / sub
        if p.exists():
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(
            f"Could not find train/validate/test subfolders under {root}. "
            "Run preprocess.py first."
        )
    return candidates


def load_subject_arrays(data_dir: Path, subject: int) -> tuple[np.ndarray, np.ndarray]:
    """Load and concatenate all preprocessed arrays for one subject.

    For CV, we intentionally pool the existing train/validate/test arrays for the
    *same subject only*, then split them by StratifiedKFold. No trials from other
    subjects are used.
    """
    xs, ys = [], []
    for folder in _candidate_subject_dirs(data_dir):
        x_path = folder / f"data_id{subject}.npy"
        y_path = folder / f"label_id{subject}.npy"
        if x_path.exists() and y_path.exists():
            xs.append(np.load(x_path, allow_pickle=True).astype(np.float32))
            ys.append(np.load(y_path, allow_pickle=True).astype(np.int64))
    if not xs:
        raise FileNotFoundError(f"No arrays found for subject {subject} under {data_dir}/train|validate|test.")
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Subject {subject}: data/label size mismatch: {x.shape[0]} vs {y.shape[0]}")
    return x, y


def fit_standardizer(x_train: np.ndarray):
    """Fit train-fold-only normalization statistics.

    [N, C, T]      -> mean/std shape [1, C, 1]
    [N, C, T, B]   -> mean/std shape [1, C, 1, B]
    """
    if x_train.ndim == 3:
        mean = x_train.mean(axis=(0, 2), keepdims=True)
        std = x_train.std(axis=(0, 2), keepdims=True)
    elif x_train.ndim == 4:
        mean = x_train.mean(axis=(0, 2), keepdims=True)
        std = x_train.std(axis=(0, 2), keepdims=True)
    else:
        raise ValueError(f"Unsupported data shape for standardization: {x_train.shape}")
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def reset_spiking_state(model: nn.Module) -> None:
    try:
        functional.reset_net(model)
    except Exception:
        pass


def infer_shape(x: np.ndarray) -> tuple[int, int]:
    """Return (channels, time_samples) for [N,C,T] or [N,C,T,B]."""
    if x.ndim == 3:
        return int(x.shape[1]), int(x.shape[2])
    if x.ndim == 4:
        return int(x.shape[1]), int(x.shape[2])
    raise ValueError(f"Unsupported data shape: {x.shape}")


def build_model(args, n_channels: int, n_classes: int, time_samples: int) -> nn.Module:
    model_name = str(args.model).lower()
    if model_name != "stagemem":
        raise ValueError(f"Unknown model: {args.model}. Choices: {MODEL_CHOICES}")
    net = models.StageMem(
        in_channels=n_channels, out_num=n_classes, time_step=time_samples,
        beta=args.beta, neuron=args.neuron, alif_backend=args.alif_backend,
        readout=args.readout, phase_k=args.phase_k,
        readout_shuffle_seed=getattr(args, "readout_shuffle_seed", 314159),
        timing_mode=getattr(args, "timing_mode", "centroid"),
        classifier_head=getattr(args, "classifier_head", "linear"),
        learn_threshold=not args.plif_fixed_threshold,
        v_threshold=args.plif_init_threshold,
        alif_init_rho=args.alif_init_rho, alif_init_b=args.alif_init_b,
        learn_adapt=not args.alif_fixed_adapt,
        detach_adapt=args.alif_detach_adapt,
        spatial_enc=getattr(args, "spatial_enc", "original"),
        temporal_enc=getattr(args, "temporal_enc", "original"),
    )
    return net.to(args.torch_device)


def prepare_model_for_final_evaluation(
    model: nn.Module, calibration_data, device: torch.device
) -> dict | None:
    """StageMem requires no post-training conversion."""
    del model, calibration_data, device
    return None


def make_optimizer(args, net: nn.Module):
    name = args.optimizer.lower()

    # ALIF: split into two param groups so adaptation params (b, w_rho) get a
    # lower learning rate.  This prevents the slow adaptation time-scale from
    # conflicting with the fast membrane time-scale (root cause #1 of bimodal
    # convergence).  The split is active only when:
    #   - model=stagemem, neuron=alif, learn_adapt=True, alif_lr_ratio < 1
    use_split = (
        getattr(args, "model", "") == "stagemem"
        and getattr(args, "neuron", "") == "alif"
        and not getattr(args, "alif_fixed_adapt", False)
        and getattr(args, "alif_lr_ratio", 1.0) < 1.0
    )
    if use_split:
        adapt_set = set()
        if hasattr(net, "neuron"):
            for pname, _ in net.neuron.named_parameters():
                if pname in ("b", "w_rho"):
                    adapt_set.add(f"neuron.{pname}")
        adapt_params = [p for n, p in net.named_parameters() if n in adapt_set]
        other_params = [p for n, p in net.named_parameters() if n not in adapt_set]
        adapt_lr = args.lr * args.alif_lr_ratio
        groups = [
            {"params": other_params, "lr": args.lr},
            {"params": adapt_params, "lr": adapt_lr},
        ]
        if name == "adam":
            return torch.optim.Adam(groups, weight_decay=args.weight_decay, betas=(0.9, 0.999))
        if name == "adamw":
            return torch.optim.AdamW(groups, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    if name == "adam":
        return torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    if name == "adamw":
        return torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    raise ValueError("--optimizer must be Adam or AdamW")


def run_epoch(net, loader, optimizer, loss_fn, device: torch.device,
              grad_clip: float = 0.0,
              freeze_params: set | None = None,
              args_ref=None) -> tuple[float, float]:
    net.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for batch in loader:
        x, y = batch[:2]
        context = batch[2].to(device, non_blocking=True) if len(batch) == 3 else None
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = net(x, context) if context is not None else net(x)
        loss = loss_fn(logits, y)
        # V6: channel gate L1 regularisation
        if (getattr(net, '_gate_l1', None) is not None
                and getattr(args_ref, 'gate_lambda', 0.0) > 0):
            loss = loss + args_ref.gate_lambda * net._gate_l1
        # V6 / RQ5: spike rate regularisation
        if (getattr(net, '_last_spike_rate', None) is not None
                and getattr(args_ref, 'spike_reg', 0.0) > 0):
            sr = net._last_spike_rate
            st = getattr(args_ref, 'spike_target', 0.15)
            loss = loss + args_ref.spike_reg * (sr - st).pow(2)
        loss.backward()
        if freeze_params:
            # Warmup: zero out gradients of adaptation params so they don't
            # update during the membrane warm-up phase (root cause #2 fix).
            for pname, p in net.named_parameters():
                if p.grad is not None and pname in freeze_params:
                    p.grad.zero_()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
        optimizer.step()
        reset_spiking_state(net)
        total_loss += float(loss.item()) * y.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))
    return total_loss / max(total, 1), total_correct / max(total, 1)


@torch.no_grad()
def evaluate(net, loader, loss_fn, device: torch.device):
    net.eval()
    total_loss, total = 0.0, 0
    preds, labels = [], []
    spike_rate_sum, spike_rate_weight = 0.0, 0
    for batch in loader:
        x, y = batch[:2]
        context = batch[2].to(device, non_blocking=True) if len(batch) == 3 else None
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = net(x, context) if context is not None else net(x)
        loss = loss_fn(logits, y)
        r = getattr(net, "_last_spike_rate", None)   # SNN sparsity probe
        if r is not None:
            batch_weight = int(y.size(0))
            spike_rate_sum += float(r.detach().cpu()) * batch_weight
            spike_rate_weight += batch_weight
        reset_spiking_state(net)
        total_loss += float(loss.item()) * y.size(0)
        total += int(y.size(0))
        preds.append(logits.argmax(dim=1).detach().cpu().numpy())
        labels.append(y.detach().cpu().numpy())
    pred = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    true = np.concatenate(labels) if labels else np.array([], dtype=np.int64)
    if true.size == 0:
        raise ValueError("Empty evaluation loader.")
    _mean_rate = (
        float(spike_rate_sum / spike_rate_weight)
        if spike_rate_weight > 0 else float("nan"))
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "kappa": float(cohen_kappa_score(true, pred)),
        "f1_macro": float(f1_score(true, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(true, pred, average="macro", zero_division=0)),
        "firing_rate": _mean_rate,
        "confusion_matrix": confusion_matrix(true, pred).tolist(),
        "y_true": true.tolist(),
        "y_pred": pred.tolist(),
    }


def _train_single(args, x_train, y_train, x_val, y_val, x_test, y_test,
                  n_classes, subject, seed, fold, return_model: bool = False):
    """Train exactly one model for one fold with ``args.phase_k`` fixed.

    ``return_model=True`` is used by the online and interpretation experiments;
    the standard CV path keeps the historical ``(result, detail)`` return type.
    """
    seed_everything(seed + fold * 1000 + subject, deterministic=not args.nondeterministic)

    n_channels, time_samples = infer_shape(x_train)
    net = build_model(args, n_channels, n_classes, time_samples)
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    # V6: CSP initialisation of encode_C (if requested)
    if getattr(args, 'csp_init', False) and args.model == 'stagemem' and hasattr(net, 'encode_C'):
        from tools.csp_init import csp_init_encode_C
        csp_init_encode_C(net.encode_C, x_train, y_train,
                          freeze=getattr(args, 'csp_freeze', False))

    train_loader = DataLoader(ArrayDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True, drop_last=args.drop_last)
    val_loader = DataLoader(ArrayDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(ArrayDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False, drop_last=False)

    optimizer = make_optimizer(args, net)
    loss_fn = nn.CrossEntropyLoss().to(args.torch_device)
    stopper = EarlyStopping(
        patience=args.patience,
        min_delta=getattr(args, "early_stopping_min_delta", 0.0),
        enabled=getattr(args, "early_stopping", True),
    )

    # Optional LR scheduler (default 'none' preserves the validated behaviour).
    scheduler = None
    if getattr(args, "lr_scheduler", "none") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(args.epoch), 1), eta_min=float(getattr(args, "min_lr", 1e-5)))

    # Build the set of adaptation-param names to freeze during warmup (ALIF only).
    _is_alif = (
        getattr(args, "model", "") == "stagemem"
        and getattr(args, "neuron", "") == "alif"
        and not getattr(args, "alif_fixed_adapt", False)
    )
    _warmup_n = getattr(args, "alif_warmup_epochs", 0) if _is_alif else 0
    _freeze_names: set = set()
    if _warmup_n > 0:
        for pname, _ in net.named_parameters():
            if pname in ("neuron.b", "neuron.w_rho"):
                _freeze_names.add(pname)

    start = time.time()
    history = []
    stage1_last_train_loss = float("inf")
    stage1_epochs = 0
    for epoch in range(1, args.epoch + 1):
        _freeze = _freeze_names if epoch <= _warmup_n else None
        train_loss, train_acc = run_epoch(net, train_loader, optimizer, loss_fn,
                                          args.torch_device, grad_clip=args.grad_clip,
                                          freeze_params=_freeze,
                                          args_ref=args)
        stage1_last_train_loss = float(train_loss)
        stage1_epochs = int(epoch)
        val = evaluate(net, val_loader, loss_fn, args.torch_device)
        stopper.step(val["accuracy"], net, epoch)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val["loss"],
            "val_acc": val["accuracy"],
        })
        if args.verbose and (epoch == 1 or epoch % args.log_every == 0):
            print(f"[S{subject:02d} seed={seed} fold={fold}] epoch={epoch:04d} train_acc={train_acc:.4f} val_acc={val['accuracy']:.4f}")
        if scheduler is not None:
            scheduler.step()
        if stopper.stop:
            break

    if stopper.best_state is None:
        raise RuntimeError("No best validation state was stored.")
    net.load_state_dict({
        k: v.to(args.torch_device) for k, v in stopper.best_state.items()
    })

    # Optional LOSO-style Stage 2: after model/epoch selection on validation,
    # fine-tune the selected checkpoint on train+validation. The held-out CV
    # fold remains untouched until the final evaluation below.
    stage2_history = []
    stage2_used = 0
    if int(getattr(args, "stage2_epoch", 0)) > 0:
        combined_x = np.concatenate([x_train, x_val], axis=0)
        combined_y = np.concatenate([y_train, y_val], axis=0)
        combined_loader = DataLoader(
            ArrayDataset(combined_x, combined_y),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=args.drop_last,
        )
        stage2_optimizer = torch.optim.Adam(
            net.parameters(),
            lr=float(getattr(args, "stage2_lr", 1e-4)),
            betas=(0.9, 0.999),
        )
        for stage2_epoch in range(1, int(args.stage2_epoch) + 1):
            stage2_loss, stage2_acc = run_epoch(
                net, combined_loader, stage2_optimizer, loss_fn,
                args.torch_device, grad_clip=args.grad_clip,
                args_ref=args,
            )
            stage2_used = int(stage2_epoch)
            stage2_history.append({
                "epoch": int(stage2_epoch),
                "train_loss": float(stage2_loss),
                "train_acc": float(stage2_acc),
            })
            if args.verbose and (
                    stage2_epoch == 1 or stage2_epoch % args.log_every == 0):
                print(
                    f"[S{subject:02d} seed={seed} fold={fold} stage2] "
                    f"epoch={stage2_epoch:04d} train_acc={stage2_acc:.4f} "
                    f"train_loss={stage2_loss:.6f}"
                )
            if (getattr(args, "stage2_stop_rule", "baseline") == "baseline"
                    and stage2_loss < stage1_last_train_loss):
                break

    calibration_x = np.concatenate([x_train, x_val], axis=0)
    calibration_y = np.concatenate([y_train, y_val], axis=0)
    calibration_loader = DataLoader(
        ArrayDataset(calibration_x, calibration_y),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )
    conversion = prepare_model_for_final_evaluation(
        net, calibration_loader, args.torch_device
    )

    test = evaluate(net, test_loader, loss_fn, args.torch_device)
    train_seconds = time.time() - start

    example = torch.from_numpy(x_test[:1]).to(
        args.torch_device, dtype=torch.float32)
    hardware = collect_model_metrics(
        net, example,
        warmup=getattr(args, "benchmark_warmup", 5),
        repeats=getattr(args, "benchmark_repeats", 20),
    )
    hardware = apply_measured_firing_rate(
        hardware, float(test.get("firing_rate", float("nan"))))
    firing_rate = float(hardware["average_firing_rate"])

    result = FoldResult(
        dataset=args.dataset,
        model=args.model,
        subject=int(subject),
        seed=int(seed),
        fold=int(fold),
        n_train=int(len(y_train)),
        n_val=int(len(y_val)),
        n_test=int(len(y_test)),
        accuracy=float(test["accuracy"]),
        balanced_accuracy=float(test["balanced_accuracy"]),
        kappa=float(test["kappa"]),
        f1_macro=float(test["f1_macro"]),
        recall_macro=float(test["recall_macro"]),
        best_val_acc=float(stopper.best),
        best_epoch=int(stopper.best_epoch),
        stage1_epochs=int(stage1_epochs),
        stage2_epochs=int(stage2_used),
        early_stopped=bool(stopper.stop),
        train_seconds=float(train_seconds),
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
        selected_phase_k=(
            int(getattr(args, "phase_k", -1))
            if args.model == "stagemem" else -1),
        firing_rate=firing_rate,
        n_mac=int(hardware["macs"]),
        n_ac_effective=float(hardware["effective_acs"]),
        energy_pJ=float(hardware["energy_45nm_pj"]),
        energy_uJ=float(hardware["energy_45nm_uj"]),
    )
    detail = {
        "result": asdict(result),
        "history": history,
        "stage2_history": stage2_history,
        "training_selection": {
            "early_stopping_enabled": bool(getattr(args, "early_stopping", True)),
            "early_stopping_min_delta": float(getattr(args, "early_stopping_min_delta", 0.0)),
            "best_epoch": int(stopper.best_epoch),
            "stage1_epochs_run": int(stage1_epochs),
            "stage2_epochs_run": int(stage2_used),
            "stage2_stop_rule": str(getattr(args, "stage2_stop_rule", "baseline")),
        },
        "conversion": (
            getattr(net, "conversion_metadata")()
            if callable(getattr(net, "conversion_metadata", None))
            else conversion
        ),
        "confusion_matrix": test["confusion_matrix"],
        "y_true": test["y_true"],
        "y_pred": test["y_pred"],
    }
    if return_model:
        return result, detail, net
    return result, detail


def train_one_fold(args, x_train, y_train, x_val, y_val, x_test, y_test, n_classes, subject, seed, fold) -> tuple[FoldResult, dict]:
    """Fold entry point.

    Default: train a single model with args.phase_k.
    Innovation 3 (--subject_adaptive_phase_k): train one model per candidate
    phase_k, select the candidate with the highest *validation* accuracy (the
    test fold is never consulted), and report that model. The chosen phase_k is
    stored in result.selected_phase_k and detail['phase_k_selection'].
    """
    if not getattr(args, "subject_adaptive_phase_k", False):
        return _train_single(args, x_train, y_train, x_val, y_val, x_test, y_test,
                             n_classes, subject, seed, fold)

    candidates = getattr(args, "phase_k_candidates_list", None) or [args.phase_k]
    best = None                    # (val_acc, result, detail, k)
    selection_log = []
    for k in candidates:
        args_k = copy.copy(args)
        args_k.phase_k = int(k)
        res_k, det_k = _train_single(args_k, x_train, y_train, x_val, y_val, x_test, y_test,
                                     n_classes, subject, seed, fold)
        val_acc = float(res_k.best_val_acc)
        selection_log.append({"phase_k": int(k), "val_acc": val_acc,
                              "test_acc": float(res_k.accuracy)})
        if best is None or val_acc > best[0]:
            best = (val_acc, res_k, det_k, int(k))
        print(f"    [adaptive phase_k] S{subject:02d} seed={seed} fold={fold} "
              f"k={k}: val_acc={val_acc:.4f} test_acc={res_k.accuracy:.4f}")

    _, result, detail, chosen_k = best
    print(f"    [adaptive phase_k] -> selected k={chosen_k} "
          f"(val_acc={best[0]:.4f}, test_acc={result.accuracy:.4f})")
    detail["phase_k_selection"] = {
        "candidates": [int(c) for c in candidates],
        "selected_phase_k": chosen_k,
        "selected_by": "val_accuracy",
        "log": selection_log,
    }
    detail["result"]["selected_phase_k"] = chosen_k
    return result, detail


def split_train_val(train_val_idx: np.ndarray, y: np.ndarray, val_ratio: float, seed: int):
    y_train_val = y[train_val_idx]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    local_train, local_val = next(splitter.split(np.zeros(len(train_val_idx)), y_train_val))
    train_idx = train_val_idx[local_train]
    val_idx = train_val_idx[local_val]
    return train_idx, val_idx


def aggregate(rows: list[FoldResult]) -> dict:
    if not rows:
        return {}
    metrics = [
        "accuracy", "balanced_accuracy", "kappa", "f1_macro", "recall_macro",
        "best_val_acc", "stage1_epochs", "stage2_epochs", "train_seconds",
        "trainable_parameters", "model_size_kb", "macs",
        "potential_acs", "effective_acs", "energy_45nm_pJ", "energy_45nm_uJ",
        "latency_batch1_ms", "throughput_samples_s", "peak_vram_mb",
    ]
    if any(getattr(r, "firing_rate", float("nan")) == getattr(r, "firing_rate", float("nan")) for r in rows):
        metrics.extend(["average_firing_rate", "firing_rate"])
    summary = {
        "n_rows": len(rows),
        "subjects": sorted({r.subject for r in rows}),
        "seeds": sorted({r.seed for r in rows}),
        "folds": sorted({r.fold for r in rows}),
        "params": int(rows[0].params),
    }
    for m in metrics:
        vals = np.asarray([getattr(r, m) for r in rows], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            summary[m] = {
                "mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan")}
        else:
            summary[m] = {
                "mean": float(finite.mean()),
                "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
                "min": float(finite.min()),
                "max": float(finite.max()),
            }
    by_subject = {}
    for subject in summary["subjects"]:
        subset = [r for r in rows if r.subject == subject]
        by_subject[str(subject)] = {
            m: float(np.nanmean([getattr(r, m) for r in subset])) for m in metrics
        }
    summary["by_subject"] = by_subject
    return summary


def write_outputs(args, rows: list[FoldResult], details: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fold_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    summary = {
        "protocol": (
            f"pooled within-subject stratified {args.n_splits}-fold CV; available "
            "session/split arrays are pooled within each subject; this is not the "
            "official session hold-out protocol; no subject mixing; "
            "validation-selected Stage 1 with optional train+validation Stage 2"
        ),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "torch_device"},
        "summary": aggregate(rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "details.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")


@torch.no_grad()
def export_fold_dynamics(
    args,
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    pooled_trial_indices: np.ndarray,
    out_dir: Path,
    subject: int,
    seed: int,
    fold: int,
) -> Path:
    """Save compact held-out dynamics for group-level analysis.

    All test trials are exported, irrespective of prediction correctness.  The
    file contains latent stage rates, the full-window post-reset membrane mean,
    logits/predictions, and compact stage-wise input log power.  Raw trials and
    full membrane trajectories are intentionally not duplicated.
    """
    if args.model != "stagemem" or not hasattr(model, "forward_dynamics"):
        raise ValueError("--export_dynamics is available only for model=stagemem.")
    if str(args.readout).lower() not in {
        "phase_membrane", "phase_membrane_mean"
    }:
        raise ValueError(
            "--export_dynamics currently requires the canonical mean-pooled "
            "joint readout (phase_membrane or phase_membrane_mean)."
        )

    from tools.readout import _phase_bounds

    model.eval()
    loader = DataLoader(
        ArrayDataset(x_test, y_test),
        batch_size=int(getattr(args, "dynamics_batch_size", 64)),
        shuffle=False,
        drop_last=False,
    )
    stage_rate_parts = []
    membrane_parts = []
    feature_parts = []
    logits_parts = []
    input_power_parts = []
    bounds = _phase_bounds(int(x_test.shape[2]), int(args.phase_k))

    for xb, _ in loader:
        xb = xb.to(args.torch_device, dtype=torch.float32)
        reset_spiking_state(model)
        dyn = model.forward_dynamics(xb)
        spikes = dyn["spike_seq"]
        membranes = dyn["membrane_seq"]
        stage_rates = torch.stack(
            [spikes[lo:hi].float().mean(0) for lo, hi in bounds], dim=1
        )
        stage_rate_parts.append(stage_rates.cpu().numpy().astype(np.float32))
        membrane_parts.append(
            membranes.float().mean(0).cpu().numpy().astype(np.float32)
        )
        feature_parts.append(
            dyn["features"].float().cpu().numpy().astype(np.float32)
        )
        logits_parts.append(
            dyn["logits"].float().cpu().numpy().astype(np.float32)
        )

        # The input is already restricted to 7--35 Hz.  This compact quantity
        # is within-window log power, not baseline-normalised ERD/ERS.
        power = torch.stack(
            [torch.log(xb[:, :, lo:hi].square().mean(-1) + 1e-8)
             for lo, hi in bounds],
            dim=1,
        )
        input_power_parts.append(power.cpu().numpy().astype(np.float32))
    reset_spiking_state(model)

    stage_rates = np.concatenate(stage_rate_parts, axis=0)
    membrane_mean = np.concatenate(membrane_parts, axis=0)
    features = np.concatenate(feature_parts, axis=0)
    logits = np.concatenate(logits_parts, axis=0)
    input_stage_log_power = np.concatenate(input_power_parts, axis=0)
    predictions = logits.argmax(axis=1).astype(np.int64)
    labels = np.asarray(y_test, dtype=np.int64)
    trial_indices = np.asarray(pooled_trial_indices, dtype=np.int64)
    if not (
        len(labels) == len(trial_indices) == stage_rates.shape[0]
        == membrane_mean.shape[0] == logits.shape[0]
    ):
        raise RuntimeError("Dynamics export row counts are inconsistent.")

    dynamics_dir = out_dir / "dynamics"
    dynamics_dir.mkdir(parents=True, exist_ok=True)
    path = dynamics_dir / f"subject_{subject:02d}_seed_{seed}_fold_{fold}.npz"
    np.savez_compressed(
        path,
        stage_rates=stage_rates,
        membrane_mean=membrane_mean,
        features=features,
        logits=logits,
        y_true=labels,
        y_pred=predictions,
        correct=(predictions == labels),
        pooled_subject_trial_index=trial_indices,
        input_stage_log_power=input_stage_log_power,
        stage_bounds=np.asarray(bounds, dtype=np.int64),
        subject=np.int64(subject),
        seed=np.int64(seed),
        fold=np.int64(fold),
        phase_k=np.int64(args.phase_k),
        sampling_rate_hz=np.float32(args.sampling_rate),
        channel_names=np.asarray(channel_names(args.channels, args.dataset)),
    )
    return path


def setup_device(args) -> None:
    """Resolve args.torch_device from args.device (shared by main() and ablation.py)."""
    if str(args.device).lower() == "cpu":
        args.torch_device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. The CuPy ALIF kernel requires CUDA. "
                               "Use --device cpu (with --alif_backend torch) only for small debugging.")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
        args.torch_device = torch.device("cuda:0")


def run_cv(args) -> tuple[list[FoldResult], list[dict], dict, Path]:
    """Run the full subject-wise stratified 5-fold CV for the given args.

    Returns (rows, details, summary, out_dir). Both cv5.main() and ablation.py
    call this so the CV protocol is defined in exactly one place.
    """
    n_classes = dataset_num_classes(args.dataset)
    data_dir = Path(args.data_dir) if args.data_dir else default_processed_dir(args.dataset, args.model, args.channels)
    if not data_dir.exists():
        raise FileNotFoundError(f"Processed data directory not found: {data_dir}. Run preprocess.py first.")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = args.tag or (
        f"{args.dataset}_{args.model}_cv{args.n_splits}_"
        f"{len(args.seeds_list)}seed_stage2{args.stage2_epoch}_{timestamp}"
    )
    out_dir = Path(args.result_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "protocol.txt").write_text(
        "\n".join([
            "Protocol: subject-wise stratified 5-fold CV",
            "No subject mixing: each subject is split independently.",
            (
                "Pooling rule: all available train/validate/test arrays for the same "
                "subject are concatenated before stratified CV."
            ),
            (
                "Scope: this is pooled within-subject CV, not the official BCI "
                "session hold-out protocol; do not compare its values directly with "
                "official hold-out results."
            ),
            f"Seeds: {args.seeds_list}",
            f"Dataset: {args.dataset}",
            f"Model: {args.model}",
            "Post-training conversion: n/a",
            f"Neuron: {getattr(args, 'neuron', 'n/a')}",
            f"Readout: {getattr(args, 'readout', 'n/a')}  phase_k: {getattr(args, 'phase_k', 'n/a')}  "
            f"timing_mode: {getattr(args, 'timing_mode', 'n/a')}",
            f"Classifier head: {getattr(args, 'classifier_head', 'linear')}",
            f"Subject-adaptive phase_k: {getattr(args, 'subject_adaptive_phase_k', False)}  "
            f"candidates: {getattr(args, 'phase_k_candidates_list', [getattr(args, 'phase_k', 4)])}",
            f"Data dir: {data_dir}",
            f"Channels preset: {args.channels}; channels: {channel_names(args.channels, args.dataset)}",
            f"Validation ratio from training folds: {args.val_ratio}",
            f"Early stopping: {args.early_stopping}; patience={args.patience}; "
            f"min_delta={args.early_stopping_min_delta}",
            f"Stage 2: epochs={args.stage2_epoch}; lr={args.stage2_lr}; "
            f"stop_rule={args.stage2_stop_rule}; data=train+validation only",
            f"Standardize train-fold-only: {args.standardize}",
            "45 nm proxy: E = 4.6 pJ*MACs + 0.9 pJ*effective_ACs; ANN effective_ACs=0.",
        ]),
        encoding="utf-8",
    )

    rows: list[FoldResult] = []
    details: list[dict] = []

    print(f"Running {args.model} on {args.dataset} with subject-wise stratified {args.n_splits}-fold CV.")
    print(f"Subjects={args.subjects_list}, seeds={args.seeds_list}, data_dir={data_dir}")
    for subject in args.subjects_list:
        x, y = load_subject_arrays(data_dir, subject)
        unique, counts = np.unique(y, return_counts=True)
        print(f"Subject {subject:02d}: X={x.shape}, labels={dict(zip(unique.tolist(), counts.tolist()))}")
        if len(unique) != n_classes:
            print(f"Warning: subject {subject} has {len(unique)} classes, expected {n_classes}.")
        if np.min(counts) < args.n_splits:
            raise ValueError(f"Subject {subject}: smallest class count {np.min(counts)} < n_splits={args.n_splits}.")

        for seed in args.seeds_list:
            skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=seed)
            for fold, (train_val_idx, test_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
                train_idx, val_idx = split_train_val(train_val_idx, y, args.val_ratio, seed + fold * 17 + subject * 31)

                x_train, y_train = x[train_idx].copy(), y[train_idx].copy()
                x_val, y_val = x[val_idx].copy(), y[val_idx].copy()
                x_test, y_test = x[test_idx].copy(), y[test_idx].copy()

                if args.standardize:
                    mean, std = fit_standardizer(x_train)
                    x_train = apply_standardizer(x_train, mean, std)
                    x_val = apply_standardizer(x_val, mean, std)
                    x_test = apply_standardizer(x_test, mean, std)

                print(f"  seed={seed} fold={fold}: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
                if getattr(args, "export_dynamics", False):
                    if getattr(args, "subject_adaptive_phase_k", False):
                        raise ValueError(
                            "--export_dynamics cannot be combined with "
                            "--subject_adaptive_phase_k."
                        )
                    row, detail, trained_model = _train_single(
                        args,
                        x_train, y_train,
                        x_val, y_val,
                        x_test, y_test,
                        n_classes=n_classes,
                        subject=subject,
                        seed=seed,
                        fold=fold,
                        return_model=True,
                    )
                    dynamics_path = export_fold_dynamics(
                        args, trained_model, x_test, y_test, test_idx, out_dir,
                        subject, seed, fold,
                    )
                    detail["dynamics_file"] = str(dynamics_path)
                    del trained_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    row, detail = train_one_fold(
                        args,
                        x_train, y_train,
                        x_val, y_val,
                        x_test, y_test,
                        n_classes=n_classes,
                        subject=subject,
                        seed=seed,
                        fold=fold,
                    )
                rows.append(row)
                details.append(detail)
                write_outputs(args, rows, details, out_dir)
                print(f"    test_acc={row.accuracy:.4f}  latency={row.latency_batch1_ms:.3f} ms  "
                      f"throughput={row.throughput_samples_s:.1f}/s  "
                      f"energy={row.energy_45nm_uJ:.6f} uJ")

    summary = aggregate(rows)
    print("\nFinished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved results to: {out_dir}")
    return rows, details, summary, out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified subject-wise stratified 5-fold CV runner")
    parser.add_argument("--dataset", type=str, default="bciiv2a", help="bciiv2a or bciiv2b")
    parser.add_argument("--model", type=str, default="stagemem", choices=MODEL_CHOICES)
    parser.add_argument("--data_dir", type=str, default=None, help="Processed array directory. Defaults depend on dataset/model.")
    parser.add_argument("--subjects", type=str, default="1-9", help="Subject list, e.g. 1-9 or 1,3,5")
    parser.add_argument("--channels", type=str, default="all", help="Channel preset used by preprocessing: all/8/4/2 for 2a; all/2 for 2b")
    parser.add_argument("--n_splits", "--folds", dest="n_splits", type=int, default=5,
                        help="Number of CV folds (alias: --folds).")
    parser.add_argument("--seeds", "--seed", dest="seeds", type=str, default="2025",
                        help="Evaluation seed(s). Default is a single seed 2025 (fast). "
                             "Pass e.g. 2023,2024,2025 to average over 3 seeds.")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation ratio split from the training folds.")
    parser.add_argument("--standardize", action=argparse.BooleanOptionalAction, default=True,
                        help="Fit train-fold-only channel-wise standardization and apply to val/test. "
                             "Default on for StageMem. Disable with --no-standardize.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, default="Adam", choices=["Adam", "AdamW"])
    parser.add_argument("--lr_scheduler", type=str, default="none", choices=["none", "cosine"],
                        help="Optional LR schedule. 'cosine': CosineAnnealingLR over --epoch to --min_lr. "
                             "Default 'none' keeps the validated constant-LR behaviour.")
    parser.add_argument("--min_lr", type=float, default=1e-5,
                        help="Final LR for --lr_scheduler cosine (eta_min).")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--epoch", "--epochs", dest="epoch", type=int, default=None,
                        help="Maximum Stage-1 epochs per fold (alias: --epochs). "
                             "Dataset default: 1500 for 2a, 1000 for 2b.")
    parser.add_argument("--early_stopping", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable validation early stopping while always retaining the best checkpoint.")
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0,
                        help="Minimum validation-accuracy improvement that resets patience.")
    parser.add_argument("--patience", type=int, default=None,
                        help="Early-stopping patience. Default comes from the dataset profile.")
    parser.add_argument("--stage2_epoch", type=int, default=None,
                        help="Fine-tuning epochs on train+validation. Dataset-profile default: "
                             "600 for 2a/2b; use 0 to disable.")
    parser.add_argument("--stage2_lr", type=float, default=None,
                        help="Stage-2 learning rate. Default comes from the dataset profile.")
    parser.add_argument("--stage2_stop_rule", choices=["baseline", "fixed"], default=None,
                        help="Stage-2 stop rule. Dataset-profile default is fixed for fair budgets.")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Training batch size. Default comes from the dataset profile.")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--drop_last", action="store_true", help="Drop last incomplete training batch.")
    parser.add_argument("--beta", type=float, default=None,
                        help="StageMem hidden-channel expansion factor. Default: auto "
                             "(2.0 for bciiv2a, 8.0 for bciiv2b) based on --dataset.")
    parser.add_argument("--plif_fixed_threshold", action="store_true",
                        help="Keep the ALIF base threshold fixed. LIF/PLIF thresholds are always fixed in the formal ablation.")
    parser.add_argument("--plif_init_threshold", type=float, default=1.0,
                        help="Initial channel-wise firing threshold.")
    # ---- StageMem readout and neuron dynamics ----
    parser.add_argument("--neuron", type=str, default="alif",
                        choices=["lif", "plif", "alif"],
                        help="Formal dynamics ablation: LIF=fixed tau/no adaptation; "
                             "PLIF=learnable tau/no adaptation; ALIF=learnable tau + adaptive threshold.")
    parser.add_argument("--alif_backend", type=str, default="cupy", choices=["cupy", "torch"],
                        help="StageMem ALIF backend: fused 'cupy' kernel (GPU) or pure-torch reference.")
    parser.add_argument("--readout", type=str, default="phase_membrane",
                        choices=["phase_membrane", "phase_membrane_mean",
                                 "phase_membrane_last", "phase_membrane_max",
                                 "phase_only", "membrane_only", "membrane_mean",
                                 "membrane_last", "membrane_max", "mean", "ttfs", "isi",
                                 "repeated_global_membrane", "shuffled_phase_membrane"],
                        help="StageMem and control readouts. phase_membrane is the backwards-compatible alias of "
                             "phase_membrane_mean; repeated_global_membrane and shuffled_phase_membrane "
                             "are equal-dimensional controls for the joint readout.")
    parser.add_argument(
        "--readout_shuffle_seed", type=int, default=314159,
        help=(
            "Fixed time-index permutation seed used only by "
            "--readout shuffled_phase_membrane. The same assignment is retained "
            "for training and test."
        ),
    )
    parser.add_argument(
        "--classifier_head",
        choices=["linear", "stagemem_matched_mlp"],
        default="linear",
        help=(
            "Classifier after the readout. stagemem_matched_mlp is only valid with "
            "--readout mean and automatically matches the StageMem linear-head "
            "parameter budget as closely as integer hidden width permits."
        ),
    )
    parser.add_argument("--phase_k", "--phase_folds", dest="phase_k", type=int, default=None,
                        help="Number of phase bins/folds for the phase readout (alias: --phase_folds). "
                             "Dataset default: 4 for 2a, 8 for 2b.")
    parser.add_argument("--timing_mode", type=str, default="centroid",
                        choices=["centroid", "early_late", "full"],
                        help="Spike-timing descriptor for the *_timing readouts (Innovation 2). "
                             "centroid = temporal firing centroid only; "
                             "early_late = early/late rate + diff; full = both.")
    # ---- Innovation 3: subject-adaptive temporal window (phase_k) selection ----
    parser.add_argument("--subject_adaptive_phase_k", action="store_true",
                        help="Innovation 3: per fold, pick phase_k from --phase_k_candidates "
                             "by validation accuracy (never touches the test fold).")
    parser.add_argument("--phase_k_candidates", type=str, default="2,4,8",
                        help="Candidate phase_k values for --subject_adaptive_phase_k, e.g. '2,4,8'.")
    parser.add_argument("--alif_init_rho", type=float, default=0.5,
                        help="Initial ALIF adaptation time-constant rho in (0,1). "
                             "Default 0.5 (steady-state a_inf = spike_rate / 0.5 ≈ 1). "
                             "OLD default was 0.9 which caused a_inf ≈ 5 and gradient explosion.")
    parser.add_argument("--alif_init_b", type=float, default=0.01,
                        help="Initial ALIF adaptation strength b. "
                             "Default 0.01 (threshold shift = b * a_inf ≈ 0.01). "
                             "OLD default was 0.1 which caused threshold to grow 0.5 above theta0.")
    parser.add_argument("--alif_fixed_adapt", action="store_true", help="Freeze ALIF adaptation params (b, rho).")
    parser.add_argument("--alif_detach_adapt", action="store_true", default=True,
                        help="Detach the spike that feeds the adaptation recurrence "
                             "(cuts s_t -> a_{t+1} gradient edge, reduces gradient variance). "
                             "Default True. Disable with --no_alif_detach_adapt.")
    parser.add_argument("--no_alif_detach_adapt", dest="alif_detach_adapt", action="store_false")
    parser.add_argument("--alif_lr_ratio", type=float, default=0.05,
                        help="LR multiplier for ALIF adaptation params (b, w_rho). "
                             "Default 0.05 → adapt_lr = lr × 0.05. "
                             "Prevents adaptation parameters from conflicting with membrane dynamics.")
    parser.add_argument("--alif_warmup_epochs", type=int, default=150,
                        help="Freeze adaptation params (b, w_rho) for this many epochs. "
                             "Lets membrane dynamics stabilise before adaptation turns on. "
                             "Default 150. Set 0 to disable warmup.")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                        help="Max-norm gradient clipping applied before optimizer.step(). "
                             "Default 1.0. Set to 0 to disable (not recommended for ALIF).")
    parser.add_argument("--device", type=str, default="0", help="CUDA index, e.g. 0; or cpu for ANN debugging.")
    parser.add_argument("--result_dir", type=str, default="./results_cv5")
    parser.add_argument("--tag", type=str, default=None, help="Optional name for the output subfolder.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--nondeterministic", action="store_true")
    parser.add_argument("--sampling_rate", type=float, default=250.0)
    parser.add_argument("--benchmark_warmup", type=int, default=5,
                        help="Batch-size-1 inference warm-up iterations.")
    parser.add_argument("--benchmark_repeats", type=int, default=20,
                        help="Timed batch-size-1 inference iterations.")
    parser.add_argument(
        "--export_dynamics", action="store_true",
        help=(
            "For the canonical StageMem readout, export every held-out trial's "
            "stage rates, membrane mean, predictions and compact input-stage "
            "log power for group-level analysis."
        ),
    )
    parser.add_argument(
        "--dynamics_batch_size", type=int, default=64,
        help="Inference batch size used only for --export_dynamics.",
    )
    # ---- V6: spatial encoder ----
    parser.add_argument("--spatial_enc", type=str, default="original",
                        choices=["original", "gate"],
                        help="Spatial encoding strategy. 'gate': add learnable per-channel "
                             "gate before encode_C (adds C_in params, L1 sparsity via --gate_lambda).")
    parser.add_argument("--gate_lambda", type=float, default=1e-3,
                        help="L1 regularisation weight for ChannelGate. Only active when "
                             "--spatial_enc gate. Default 1e-3.")
    parser.add_argument("--csp_init", action=argparse.BooleanOptionalAction, default=True,
                        help="Initialise encode_C.weight with per-fold CSP spatial filters. "
                             "Default on for StageMem. Disable with --no-csp_init.")
    parser.add_argument("--csp_freeze", action="store_true",
                        help="Freeze encode_C after CSP initialisation (pure CSP, no fine-tuning).")
    # ---- V6: temporal encoder ----
    parser.add_argument("--temporal_enc", type=str, default="original",
                        choices=["original", "none"],
                        help="Original depthwise temporal convolution or complete removal.")
    # ---- V6 / RQ5: spike sparsity ----
    parser.add_argument("--spike_reg", type=float, default=0.0,
                        help="RQ5 spike-rate regularisation coefficient lambda. "
                             "Loss += lambda * (mean_spike_rate - spike_target)^2. Default 0 (off).")
    parser.add_argument("--spike_target", type=float, default=0.15,
                        help="RQ5 target mean firing rate for spike_reg. Default 0.15.")

    return parser


def finalize_args(args):
    """Post-process a parsed args namespace (normalisation + list parsing).

    Shared by cv5.main() and ablation.py so both derive identical defaults.
    """
    args.dataset = normalize_dataset(args.dataset)
    args.channels = normalize_channels(args.channels, args.dataset)
    profile = get_best_config(args.dataset)
    # Explicit CLI values always win.  Missing values are resolved from one
    # central profile so model comparisons and ablations use identical budgets.
    if args.beta is None:
        args.beta = profile.beta
    if args.phase_k is None:
        args.phase_k = profile.phase_k
    if args.epoch is None:
        args.epoch = profile.epoch
    if args.patience is None:
        args.patience = profile.patience
    if args.batch_size is None:
        args.batch_size = profile.batch_size
    if args.stage2_epoch is None:
        args.stage2_epoch = profile.stage2_epoch
    if args.stage2_lr is None:
        args.stage2_lr = profile.stage2_lr
    if args.stage2_stop_rule is None:
        args.stage2_stop_rule = profile.stage2_stop_rule
    if int(args.epoch) < 1:
        raise ValueError("--epoch must be >= 1")
    if int(args.phase_k) < 1:
        raise ValueError("--phase_k must be >= 1")
    if int(args.n_splits) < 2:
        raise ValueError("--n_splits/--folds must be >= 2")
    if int(args.patience) < 1:
        raise ValueError("--patience must be >= 1")
    if int(args.batch_size) < 1:
        raise ValueError("--batch_size must be >= 1")
    if int(args.stage2_epoch) < 0:
        raise ValueError("--stage2_epoch must be >= 0")
    if float(args.stage2_lr) <= 0:
        raise ValueError("--stage2_lr must be > 0")
    if float(args.early_stopping_min_delta) < 0:
        raise ValueError("--early_stopping_min_delta must be >= 0")
    if int(args.dynamics_batch_size) < 1:
        raise ValueError("--dynamics_batch_size must be >= 1")
    args.subjects_list = parse_subjects(args.subjects, args.dataset)
    args.seeds_list = parse_seed_list(args.seeds)
    # Innovation 3: candidate temporal-window counts
    args.phase_k_candidates_list = [int(x) for x in str(args.phase_k_candidates).split(",") if str(x).strip()]
    return args


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    finalize_args(args)
    print(f"Evaluating with seed(s): {args.seeds_list}"
          + ("" if len(args.seeds_list) == 1 else "  (multi-seed average)"))

    setup_device(args)
    run_cv(args)


if __name__ == "__main__":
    main()
