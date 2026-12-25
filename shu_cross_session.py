#!/usr/bin/env python3
"""SHU Session-1 to Session-2..5 cross-session evaluation.

The protocol is defined as follows:

* Session 1 is the only source session.
* The first 80% of Session-1 trials train Stage 1 and the final 20% validate it.
* Stage 1: source-only training with strict source validation early stopping.
* StageMem optionally uses a parameter-free VREx+CORAL objective over
  class-stratified temporal pseudo-domains from Session 1.
* Stage 2 is disabled; the best source-validation checkpoint is evaluated.
* Source Session 1 and every target session are Euclidean-aligned separately.
* Sessions 2--5 are evaluated separately and never affect training, stopping,
  checkpoint selection, or hyperparameters.
* The project keeps its 7--35 Hz preprocessing and seeds 2025/2026/2027.

The original toolbox regenerates the dataset and retrains once per selected
test session.  Since the target session is not used by training, this runner
trains once per subject/seed and evaluates the same unchanged checkpoint on all
selected target sessions.  This is protocol-equivalent and avoids fourfold
redundant training.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch import nn
from torch.utils.data import DataLoader

import cv5
from experiment_profiles import get_best_config
from tools.model_metrics import collect_model_metrics, apply_measured_firing_rate
from tools.domain_generalization import (
    DomainBalancedBatchSampler,
    class_stratified_temporal_domains,
    run_domain_generalization_epoch,
)
from loso_ea import AugmentedArrayDataset, apply_ea, ea_matrix


READOUT_CHOICES = ("mean", "phase_only", "membrane_only", "phase_membrane")


def parse_ids(value: str, maximum: int = 25) -> list[int]:
    selected: list[int] = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            first, last = token.split("-", 1)
            selected.extend(range(int(first), int(last) + 1))
        else:
            selected.append(int(token))
    selected = sorted(set(selected))
    if not selected or any(x < 1 or x > maximum for x in selected):
        raise ValueError(f"IDs must be in 1..{maximum}.")
    return selected


def parse_seeds(value: str) -> list[int]:
    seeds = [int(x.strip()) for x in str(value).split(",") if x.strip()]
    if not seeds:
        raise ValueError("--seeds must not be empty.")
    return seeds


def load_session(root: Path, session: int, subject: int) -> tuple[np.ndarray, np.ndarray]:
    folder = root / f"session_{session:02d}"
    x_path = folder / f"data_id{subject}.npy"
    y_path = folder / f"label_id{subject}.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing {x_path} or {y_path}. Run preprocess_shu.py first."
        )
    x = np.load(x_path, allow_pickle=False).astype(np.float32)
    y = np.load(y_path, allow_pickle=False).astype(np.int64).reshape(-1)
    if x.ndim != 3 or x.shape[0] != len(y):
        raise ValueError(
            f"sub-{subject:03d} session {session}: incompatible shapes "
            f"{x.shape}, {y.shape}"
        )
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError(
            f"sub-{subject:03d} session {session}: expected labels 0/1, "
            f"got {np.unique(y).tolist()}"
        )
    return x, y


def prepare_session_input(x: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Apply label-free session-wise Euclidean alignment."""
    result = x.astype(np.float32, copy=False)
    if args.ea:
        result = apply_ea(
            result, ea_matrix(result, shrinkage=args.ea_shrinkage)
        )
    return result.astype(np.float32, copy=False)


def evaluate_validation_domains(
    model: nn.Module,
    x_val: np.ndarray,
    y_val: np.ndarray,
    domain_ids: np.ndarray,
    loss_fn: nn.Module,
    args: argparse.Namespace,
) -> dict:
    accuracies: dict[int, float] = {}
    counts: dict[int, int] = {}
    for domain in sorted(int(x) for x in np.unique(domain_ids)):
        mask = domain_ids == domain
        loader = DataLoader(
            cv5.ArrayDataset(x_val[mask], y_val[mask]),
            batch_size=args.batch_size, shuffle=False, drop_last=False,
        )
        result = cv5.evaluate(model, loader, loss_fn, args.torch_device)
        accuracies[domain] = float(result["accuracy"])
        counts[domain] = int(mask.sum())
    values = np.asarray(list(accuracies.values()), dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    worst = float(values.min())
    pooled = float(sum(accuracies[d] * counts[d] for d in accuracies) / sum(counts.values()))
    score = mean if args.val_selection == "mean" else mean - args.val_std_penalty * std
    return {
        "score": float(score), "mean": mean, "std": std, "worst": worst,
        "pooled": pooled, "by_domain": accuracies,
    }


def split_session_one(
    x: np.ndarray,
    y: np.ndarray,
    *,
    strategy: str,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < float(val_ratio) < 1.0:
        raise ValueError("--val_ratio must be between 0 and 1.")
    if strategy == "tail":
        # Matches ho.py: ceil(N * (1 - validationSet)) is the boundary.
        boundary = int(math.ceil(len(y) * (1.0 - float(val_ratio))))
        train_idx = np.arange(0, boundary, dtype=np.int64)
        val_idx = np.arange(boundary, len(y), dtype=np.int64)
    elif strategy == "stratified":
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=float(val_ratio), random_state=int(seed)
        )
        train_idx, val_idx = next(splitter.split(np.zeros(len(y)), y))
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Session-1 train/validation split produced an empty set.")
    train_classes = set(np.unique(y[train_idx]).tolist())
    val_classes = set(np.unique(y[val_idx]).tolist())
    if train_classes != {0, 1} or val_classes != {0, 1}:
        raise ValueError(
            "Session-1 split must contain both classes in train and validation. "
            f"train={sorted(train_classes)}, val={sorted(val_classes)}. "
            "Use --split_strategy stratified only if the supplied trial order "
            "cannot support the reference tail split."
        )
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx], train_idx, val_idx


class ReferenceEarlyStopping:
    """Strict best-accuracy tracker matching valInacc NoDecrease semantics."""

    def __init__(self, patience: int, min_delta: float = 0.0, enabled: bool = True):
        if int(patience) < 1:
            raise ValueError("patience must be >= 1")
        if float(min_delta) < 0:
            raise ValueError("min_delta must be >= 0")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.enabled = bool(enabled)
        self.best = -float("inf")
        self.counter = 0
        self.best_epoch = -1
        self.best_state: dict | None = None
        self.best_optimizer_state: dict | None = None
        self.stop = False

    def step(
        self,
        value: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
    ) -> None:
        value = float(value)
        improved = self.best_state is None or value > self.best + self.min_delta
        if improved:
            self.best = value
            self.counter = 0
            self.best_epoch = int(epoch)
            self.best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
            self.best_optimizer_state = copy.deepcopy(optimizer.state_dict())
        else:
            self.counter += 1
        self.stop = bool(self.enabled and self.counter >= self.patience)


def make_model_args(cli: argparse.Namespace) -> argparse.Namespace:
    profile = get_best_config("shu")
    profile_fields = {
        "phase_k": profile.phase_k,
        "beta": profile.beta,
        "epoch": profile.epoch,
        "patience": profile.patience,
        "batch_size": profile.batch_size,
        "lr": profile.learning_rate,
        "val_ratio": profile.val_ratio,
        "stage2_epoch": profile.stage2_epoch,
        "stage2_lr": profile.stage2_lr,
        "stage2_stop_rule": profile.stage2_stop_rule,
        "split_strategy": profile.split_strategy,
        "standardize": profile.standardize,
        "test_sessions": profile.test_sessions,
        "dropout": profile.dropout,
    }
    for name, value in profile_fields.items():
        if getattr(cli, name, None) is None:
            setattr(cli, name, value)
    if cli.seeds is None:
        cli.seeds = profile.default_seeds

    args = cv5.build_arg_parser().parse_args([])
    args.dataset = "shu"
    args.model = cli.model
    args.readout = cli.readout
    args.neuron = "alif"
    args.temporal_enc = "original"
    args.spatial_enc = "original"
    args.phase_k = int(cli.phase_k)
    args.beta = float(cli.beta)
    args.epoch = int(cli.epoch)
    args.patience = int(cli.patience)
    args.batch_size = int(cli.batch_size)
    args.lr = float(cli.lr)
    args.val_ratio = float(cli.val_ratio)
    args.early_stopping = bool(cli.early_stopping)
    args.early_stopping_min_delta = float(cli.early_stopping_min_delta)
    args.stage2_epoch = int(cli.stage2_epoch)
    args.stage2_lr = float(cli.stage2_lr)
    args.stage2_stop_rule = str(cli.stage2_stop_rule)
    args.split_strategy = str(cli.split_strategy)
    args.standardize = bool(cli.standardize)
    args.ea = bool(cli.ea)
    args.ea_shrinkage = float(cli.ea_shrinkage)
    args.dg = bool(cli.dg)
    args.dg_objective = str(cli.dg_objective)
    args.dg_vrex_weight = float(cli.dg_vrex_weight)
    args.dg_coral_weight = float(cli.dg_coral_weight)
    args.dg_warmup_epochs = int(cli.dg_warmup_epochs)
    args.dg_ramp_epochs = int(cli.dg_ramp_epochs)
    args.dg_pseudo_domains = int(cli.dg_pseudo_domains)
    args.val_selection = str(cli.val_selection)
    args.val_std_penalty = float(cli.val_std_penalty)
    args.augment = bool(cli.augment)
    args.aug_probability = float(cli.aug_probability)
    args.aug_time_shift = int(cli.aug_time_shift)
    args.aug_amplitude = float(cli.aug_amplitude)
    args.aug_noise_std = float(cli.aug_noise_std)
    args.aug_time_mask = int(cli.aug_time_mask)
    args.aug_channel_drop = float(cli.aug_channel_drop)
    args.test_sessions_list = parse_ids(cli.test_sessions, maximum=5)
    if any(session < 2 for session in args.test_sessions_list):
        raise ValueError("--test_sessions may only contain sessions 2..5.")
    args.seeds_list = parse_seeds(cli.seeds)
    args.subjects_list = parse_ids(cli.subjects)
    args.device = cli.device
    args.csp_init = bool(cli.csp_init and cli.model == "stagemem")
    args.verbose = cli.verbose
    args.log_every = cli.log_every
    args.alif_backend = cli.alif_backend
    args.nondeterministic = cli.nondeterministic
    args.benchmark_warmup = cli.benchmark_warmup
    args.benchmark_repeats = cli.benchmark_repeats
    args.dropout = float(cli.dropout)
    if args.dg_pseudo_domains < 2:
        raise ValueError("--dg_pseudo_domains must be >= 2.")
    if args.dg_vrex_weight < 0 or args.dg_coral_weight < 0:
        raise ValueError("DG weights must be >= 0.")
    if args.stage2_epoch != 0:
        raise ValueError("StageMem SHU Stage 2 is disabled; use --stage2_epoch 0.")
    cv5.setup_device(args)
    return args


def _restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    state: dict | None,
    device: torch.device,
    learning_rate: float,
) -> None:
    if state is not None:
        optimizer.load_state_dict(state)
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def train_subject(
    args: argparse.Namespace,
    root: Path,
    subject: int,
    seed: int,
) -> tuple[list[dict], dict]:
    x_s1_raw, y_s1 = load_session(root, 1, subject)
    x_s1 = prepare_session_input(x_s1_raw, args)
    x_train, y_train, x_val, y_val, train_idx, val_idx = split_session_one(
        x_s1,
        y_s1,
        strategy=args.split_strategy,
        val_ratio=args.val_ratio,
        seed=seed,
    )

    if args.standardize:
        mean, std = cv5.fit_standardizer(x_train)
        x_train = cv5.apply_standardizer(x_train, mean, std)
        x_val = cv5.apply_standardizer(x_val, mean, std)
    else:
        mean = std = None

    tests: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for session in args.test_sessions_list:
        x_test_raw, y_test = load_session(root, session, subject)
        x_test = prepare_session_input(x_test_raw, args)
        if args.standardize:
            x_test = cv5.apply_standardizer(x_test, mean, std)
        tests[session] = (x_test, y_test)

    # The reference reloads one fixed initialization for every subject.
    cv5.seed_everything(seed, deterministic=not args.nondeterministic)
    model = cv5.build_model(args, x_train.shape[1], 2, x_train.shape[2])
    if args.csp_init and args.model == "stagemem" and hasattr(model, "encode_C"):
        from tools.csp_init import csp_init_encode_C
        csp_init_encode_C(model.encode_C, x_train, y_train, freeze=args.csp_freeze)

    optimizer = cv5.make_optimizer(args, model)
    loss_fn = nn.CrossEntropyLoss().to(args.torch_device)
    stopper = ReferenceEarlyStopping(
        args.patience,
        min_delta=args.early_stopping_min_delta,
        enabled=args.early_stopping,
    )
    train_domains = class_stratified_temporal_domains(
        y_train, args.dg_pseudo_domains, positions=train_idx
    )
    val_domains = class_stratified_temporal_domains(
        y_val, min(args.dg_pseudo_domains, max(2, len(y_val) // 4)), positions=val_idx
    )
    if args.dg:
        train_dataset = AugmentedArrayDataset(
            x_train, y_train, args, domain_ids=train_domains
        )
        train_sampler = DomainBalancedBatchSampler(
            train_domains, args.batch_size, seed=seed + subject * 1009, drop_last=True
        )
        train_loader = DataLoader(train_dataset, batch_sampler=train_sampler)
    else:
        train_sampler = None
        train_loader = DataLoader(
            cv5.ArrayDataset(x_train, y_train),
            batch_size=args.batch_size, shuffle=True, drop_last=False,
        )
    freeze_names = {
        name for name, _ in model.named_parameters()
        if name in {"neuron.b", "neuron.w_rho"}
    }

    stage1_history: list[dict] = []
    stage2_history: list[dict] = []
    best_validation: dict | None = None
    started = time.time()
    for epoch in range(1, args.epoch + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if args.dg:
            dg_stats = run_domain_generalization_epoch(
                model, train_loader, optimizer, loss_fn, args.torch_device,
                epoch=epoch,
                vrex_weight=args.dg_vrex_weight,
                coral_weight=args.dg_coral_weight,
                warmup_epochs=args.dg_warmup_epochs,
                ramp_epochs=args.dg_ramp_epochs,
                objective=args.dg_objective,
                grad_clip=args.grad_clip,
                freeze_params=(
                    freeze_names if epoch <= args.alif_warmup_epochs else None
                ),
                args_ref=args,
                reset_state=cv5.reset_spiking_state,
            )
            train_loss, train_acc = dg_stats.loss, dg_stats.accuracy
        else:
            train_loss, train_acc = cv5.run_epoch(
                model, train_loader, optimizer, loss_fn, args.torch_device,
                grad_clip=args.grad_clip,
                freeze_params=(
                    freeze_names if epoch <= args.alif_warmup_epochs else None
                ),
                args_ref=args,
            )
            dg_stats = None
        validation = evaluate_validation_domains(
            model, x_val, y_val, val_domains, loss_fn, args
        )
        stopper.step(validation["score"], model, optimizer, epoch)
        if stopper.best_epoch == epoch:
            best_validation = validation
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_pooled_accuracy": validation["pooled"],
            "val_mean_accuracy": validation["mean"],
            "val_std_accuracy": validation["std"],
            "val_worst_accuracy": validation["worst"],
            "val_score": validation["score"],
        }
        if dg_stats is not None:
            history_row.update({
                "dg_erm": dg_stats.erm,
                "dg_vrex": dg_stats.vrex,
                "dg_coral": dg_stats.coral,
                "dg_vrex_weight": dg_stats.vrex_weight,
                "dg_coral_weight": dg_stats.coral_weight,
            })
        stage1_history.append(history_row)
        if args.verbose and (epoch == 1 or epoch % args.log_every == 0):
            dg_note = (
                f" vrex={dg_stats.vrex:.5f} coral={dg_stats.coral:.5f}"
                if dg_stats is not None else ""
            )
            print(
                f"[SHU sub-{subject:03d} seed={seed} stage1] "
                f"epoch={epoch:04d} train={train_acc:.4f} "
                f"val_mean={validation['mean']:.4f} "
                f"val_std={validation['std']:.4f} score={validation['score']:.4f}"
                f"{dg_note}"
            )
        if stopper.stop:
            break

    if stopper.best_state is None:
        raise RuntimeError("No Session-1 validation checkpoint was stored.")
    if best_validation is None:
        raise RuntimeError("No SHU source-validation diagnostics were stored.")
    model.load_state_dict({
        key: value.to(args.torch_device)
        for key, value in stopper.best_state.items()
    })
    # StageMem evaluates the validation-selected Stage-1 checkpoint directly.
    stage2_epochs_run = 0
    stage2_stop_reason = "disabled_stagemem"

    if args.standardize:
        calibration_x = cv5.apply_standardizer(x_s1, mean, std)
    else:
        calibration_x = x_s1
    calibration_loader = DataLoader(
        cv5.ArrayDataset(calibration_x, y_s1),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )
    conversion = cv5.prepare_model_for_final_evaluation(
        model, calibration_loader, args.torch_device
    )

    first_test_session = args.test_sessions_list[0]
    probe_x = tests[first_test_session][0][:1]
    base_hardware = collect_model_metrics(
        model,
        torch.from_numpy(probe_x).to(
            args.torch_device, dtype=torch.float32
        ),
        warmup=args.benchmark_warmup,
        repeats=args.benchmark_repeats,
    )

    rows: list[dict] = []
    session_details: dict[str, dict] = {}
    for session, (x_test, y_test) in tests.items():
        loader = DataLoader(
            cv5.ArrayDataset(x_test, y_test),
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
        )
        metrics = cv5.evaluate(model, loader, loss_fn, args.torch_device)
        hardware = apply_measured_firing_rate(
            base_hardware, metrics["firing_rate"]
        )
        row = {
            "model": args.model,
            "readout": args.readout,
            "subject": subject,
            "seed": seed,
            "train_session": 1,
            "test_session": session,
            "split_strategy": args.split_strategy,
            "standardize": args.standardize,
            "n_train_stage1": len(y_train),
            "n_val_stage1": len(y_val),
            "n_train_stage2": len(y_s1) if stage2_epochs_run else 0,
            "n_test": len(y_test),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "kappa": metrics["kappa"],
            "f1_macro": metrics["f1_macro"],
            "trainable_parameters": hardware["trainable_parameters"],
            "model_size_kb": hardware["model_size_kb"],
            "macs": hardware["macs"],
            "potential_acs": hardware["potential_acs"],
            "effective_acs": hardware["effective_acs"],
            "average_firing_rate": hardware["average_firing_rate"],
            "firing_rate": hardware["average_firing_rate"],
            "energy_45nm_pJ": hardware["energy_45nm_pj"],
            "energy_45nm_uJ": hardware["energy_45nm_uj"],
            "latency_batch1_ms": hardware["latency_batch1_ms"],
            "throughput_samples_s": hardware["throughput_samples_s"],
            "peak_vram_mb": hardware["peak_vram_mb"],
            "best_val_accuracy": best_validation["mean"],
            "best_val_pooled_accuracy": best_validation["pooled"],
            "best_val_std": best_validation["std"],
            "best_val_worst": best_validation["worst"],
            "best_val_score": best_validation["score"],
            "val_selection": args.val_selection,
            "ea": args.ea,
            "domain_generalization": args.dg,
            "dg_objective": args.dg_objective,
            "dg_vrex_weight": args.dg_vrex_weight,
            "dg_coral_weight": args.dg_coral_weight,
            "dg_pseudo_domains": args.dg_pseudo_domains,
            "augmentation": args.augment,
            "true_class_counts_json": json.dumps(
                np.bincount(y_test, minlength=2).tolist()
            ),
            "pred_class_counts_json": json.dumps(
                np.bincount(np.asarray(metrics["y_pred"]), minlength=2).tolist()
            ),
            "best_epoch": stopper.best_epoch,
            "stage1_epochs": len(stage1_history),
            "stage1_early_stopped": bool(stopper.stop),
            "stage2_epochs": stage2_epochs_run,
            "stage2_stop_rule": args.stage2_stop_rule,
            "stage2_stop_reason": stage2_stop_reason,
        }
        rows.append(row)
        session_details[str(session)] = {
            "confusion_matrix": metrics["confusion_matrix"],
            "y_true": metrics["y_true"],
            "y_pred": metrics["y_pred"],
        }
        print(
            f"  sub-{subject:03d} seed={seed} S1->S{session}: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

    detail = {
        "subject": subject,
        "seed": seed,
        "train_indices_stage1": train_idx.tolist(),
        "validation_indices_stage1": val_idx.tolist(),
        "stage1_history": stage1_history,
        "train_pseudo_domains": train_domains.tolist(),
        "validation_pseudo_domains": val_domains.tolist(),
        "best_validation": best_validation,
        "stage2_history": stage2_history,
        "stage2_stop_reason": stage2_stop_reason,
        "conversion": (
            getattr(model, "conversion_metadata")()
            if callable(getattr(model, "conversion_metadata", None))
            else conversion
        ),
        "test_sessions": session_details,
        "train_seconds": time.time() - started,
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, detail


def _sample_stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "sem": float(std / np.sqrt(array.size)) if array.size else float("nan"),
        "n": int(array.size),
    }


def session_subject_rows(rows: list[dict]) -> list[dict]:
    """Average fixed seeds within each subject and target session."""
    metrics = ("accuracy", "balanced_accuracy", "kappa", "f1_macro")
    result: list[dict] = []
    for subject in sorted({int(row["subject"]) for row in rows}):
        for session in sorted({int(row["test_session"]) for row in rows}):
            group = [
                row for row in rows
                if int(row["subject"]) == subject
                and int(row["test_session"]) == session
            ]
            if not group:
                continue
            item = {
                "subject": subject,
                "test_session": session,
                "n_seeds": len(group),
            }
            for metric in metrics:
                values = np.asarray([float(row[metric]) for row in group], dtype=float)
                item[f"{metric}_mean"] = float(values.mean())
                item[f"{metric}_seed_std"] = (
                    float(values.std(ddof=1)) if values.size > 1 else 0.0
                )
            result.append(item)
    return result


def subject_rows(rows: list[dict]) -> list[dict]:
    """One independent observation per subject after seed/session averaging."""
    metrics = ("accuracy", "balanced_accuracy", "kappa", "f1_macro")
    by_session = session_subject_rows(rows)
    result: list[dict] = []
    for subject in sorted({int(row["subject"]) for row in rows}):
        group = [row for row in by_session if int(row["subject"]) == subject]
        item = {
            "subject": subject,
            "n_target_sessions": len(group),
            "n_seeds": max(int(row["n_seeds"]) for row in group),
        }
        for metric in metrics:
            values = np.asarray([row[f"{metric}_mean"] for row in group], dtype=float)
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_session_std"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        result.append(item)
    return result


def summarize(rows: list[dict]) -> dict:
    metrics = ("accuracy", "balanced_accuracy", "kappa", "f1_macro")
    per_session_subject = session_subject_rows(rows)
    per_subject = subject_rows(rows)
    result: dict = {
        "statistical_unit": "subject",
        "n_independent_subjects": len(per_subject),
        "seed_handling": "average seeds within each subject-session first",
        "session_handling": "average target sessions within each subject before overall statistics",
        "model_selection_data": "Session 01 source validation only",
        "subject_level": {
            metric: _sample_stats(
                [row[f"{metric}_mean"] for row in per_subject]
            )
            for metric in metrics
        },
    }
    for session in sorted({int(row["test_session"]) for row in rows}):
        session_rows = [
            row for row in per_session_subject
            if int(row["test_session"]) == session
        ]
        result[f"session_01_to_{session:02d}"] = {
            metric: _sample_stats(
                [row[f"{metric}_mean"] for row in session_rows]
            )
            for metric in metrics
        }
    result["run_level_descriptive_mean_only"] = {
        metric: float(np.mean([float(row[metric]) for row in rows]))
        for metric in metrics
    }
    hardware_names = [
        "trainable_parameters", "model_size_kb", "macs", "potential_acs",
        "effective_acs", "average_firing_rate", "energy_45nm_pJ",
        "energy_45nm_uJ", "latency_batch1_ms", "throughput_samples_s",
        "peak_vram_mb",
    ]
    result["hardware_subject_level_mean"] = {}
    for name in hardware_names:
        subject_values = []
        for subject in sorted({int(row["subject"]) for row in rows}):
            values = np.asarray([
                float(row[name]) for row in rows
                if int(row["subject"]) == subject
            ], dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                subject_values.append(float(finite.mean()))
        result["hardware_subject_level_mean"][name] = (
            float(np.mean(subject_values)) if subject_values else float("nan")
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="StageMem SHU Session-1 to Session-2..5 evaluation."
    )
    parser.add_argument("--data_dir", default="./data/shu/250Hz_7-35Hz")
    parser.add_argument("--model", choices=cv5.MODEL_CHOICES, default="stagemem")
    parser.add_argument("--subjects", default="1-25")
    parser.add_argument(
        "--seeds", "--seed", dest="seeds",
        default=None,
        help="Default 2025,2026,2027, matching the previous project setting.",
    )
    parser.add_argument("--test_sessions", default=None, help="Subset of 2-5.")
    parser.add_argument("--readout", choices=READOUT_CHOICES, default="phase_membrane")
    parser.add_argument("--phase_k", "--phase_folds", dest="phase_k", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--epoch", "--epochs", dest="epoch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument(
        "--split_strategy",
        choices=["tail", "stratified"],
        default=None,
        help="tail matches the supplied ho.py; stratified is an optional robust alternative.",
    )
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reference default is off; enable explicitly for a separate sensitivity run.",
    )
    parser.add_argument(
        "--early_stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--stage2_epoch", type=int, choices=[0], default=0)
    parser.add_argument("--stage2_lr", type=float, default=None)
    parser.add_argument(
        "--stage2_stop_rule",
        choices=["reference", "fixed", "none"],
        default=None,
        help=(
            "reference: stop when source validation loss reaches the Stage-1 "
            "terminal training loss; fixed: run the full budget; none: disable."
        ),
    )
    parser.add_argument(
        "--ea", action=argparse.BooleanOptionalAction, default=True,
        help="Session-wise label-free Euclidean Alignment; target sessions are aligned independently.",
    )
    parser.add_argument("--ea_shrinkage", type=float, default=1e-4)
    parser.add_argument(
        "--dg", action=argparse.BooleanOptionalAction, default=None,
        help="Enable StageMem source-domain generalization.",
    )
    parser.add_argument(
        "--dg_objective", choices=["erm", "vrex", "coral", "vrex_coral"],
        default="vrex_coral",
    )
    parser.add_argument("--dg_vrex_weight", type=float, default=1.0)
    parser.add_argument("--dg_coral_weight", type=float, default=0.05)
    parser.add_argument("--dg_warmup_epochs", type=int, default=50)
    parser.add_argument("--dg_ramp_epochs", type=int, default=100)
    parser.add_argument("--dg_pseudo_domains", type=int, default=4)
    parser.add_argument(
        "--val_selection", choices=["mean", "mean_std"], default="mean",
    )
    parser.add_argument("--val_std_penalty", type=float, default=0.5)
    parser.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=None,
        help="Mild Session-1-only EEG augmentation; default enabled with StageMem DG.",
    )
    parser.add_argument("--aug_time_shift", type=int, default=25)
    parser.add_argument("--aug_probability", type=float, default=0.5)
    parser.add_argument("--aug_amplitude", type=float, default=0.1)
    parser.add_argument("--aug_noise_std", type=float, default=0.01)
    parser.add_argument("--aug_time_mask", type=int, default=50)
    parser.add_argument("--aug_channel_drop", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--alif_backend", choices=["cupy", "torch"], default="cupy")
    parser.add_argument(
        "--csp_init", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--result_dir", default="./results_shu_cross_session")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--nondeterministic", action="store_true")
    parser.add_argument("--benchmark_warmup", type=int, default=5)
    parser.add_argument("--benchmark_repeats", type=int, default=20)
    return parser


def run_experiment(cli: argparse.Namespace) -> tuple[list[dict], list[dict], dict, Path]:
    if cli.dg is None:
        cli.dg = str(cli.model).lower() == "stagemem"
    if cli.augment is None:
        cli.augment = bool(cli.dg and str(cli.model).lower() == "stagemem")
    args = make_model_args(cli)
    root = Path(cli.data_dir)
    rows: list[dict] = []
    details: list[dict] = []
    for seed in args.seeds_list:
        for subject in args.subjects_list:
            subject_rows, detail = train_subject(args, root, subject, seed)
            rows.extend(subject_rows)
            details.append(detail)
    if not rows:
        raise RuntimeError("No SHU result rows were generated.")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = (
        Path(cli.result_dir)
        / f"shu_cs_{cli.model}_{cli.readout}_{'dg_' if args.dg else ''}ea_stage2off_{timestamp}"
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "session_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    per_session_subject = session_subject_rows(rows)
    with (output / "session_subject_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_session_subject[0]))
        writer.writeheader()
        writer.writerows(per_session_subject)
    per_subject = subject_rows(rows)
    with (output / "subject_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_subject[0]))
        writer.writeheader()
        writer.writerows(per_subject)

    summary = summarize(rows)
    payload = {
        "protocol": {
            "alignment_source": "session-wise Euclidean alignment",
            "train_validation": (
                "session 01 only; reference tail 80/20 split by default"
            ),
            "test": (
                "selected sessions from 02..05, evaluated separately with one "
                "unchanged checkpoint"
            ),
            "test_labels_used_for_training_or_model_selection": False,
            "one_training_run_for_all_target_sessions": True,
            "why_equivalent_to_reference_retraining": (
                "target-session data are not used by training or checkpoint selection"
            ),
            "preprocessing": "project-standard 7-35 Hz band-pass",
            "euclidean_alignment": {
                "enabled": args.ea,
                "source_fit": "Session 1 only",
                "target_fit": "each target session independently without labels",
            },
            "domain_generalization": {
                "enabled": args.dg,
                "source_domains": "class-stratified temporal pseudo-domains from Session 1",
                "objective": args.dg_objective,
                "target_sessions_used_by_training_or_selection": False,
                "extra_trainable_parameters": 0,
            },
            "stage2": "disabled; strict source-validation checkpoint is evaluated directly",
            "statistical_unit": "subject; seeds and target sessions are repeated measurements",
            "model": cli.model,
            "post_training_conversion": "none",
            "hardware_metrics": (
                "batch-size-1 latency/throughput/peak VRAM and 45 nm proxy"
            ),
        },
        "arguments": {key: value for key, value in vars(cli).items()},
        "resolved": {
            "epoch": args.epoch,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "val_ratio": args.val_ratio,
            "split_strategy": args.split_strategy,
            "standardize": args.standardize,
            "stage2_epoch": args.stage2_epoch,
            "stage2_lr": args.stage2_lr,
            "stage2_stop_rule": args.stage2_stop_rule,
            "ea": args.ea,
            "val_selection": args.val_selection,
            "val_std_penalty": args.val_std_penalty,
            "dg": args.dg,
            "dg_objective": args.dg_objective,
            "dg_vrex_weight": args.dg_vrex_weight,
            "dg_coral_weight": args.dg_coral_weight,
            "dg_pseudo_domains": args.dg_pseudo_domains,
            "augmentation": args.augment,
            "seeds": args.seeds_list,
            "test_sessions": args.test_sessions_list,
        },
        "summary": summary,
        "seed_session_rows": rows,
        "session_subject_rows": per_session_subject,
        "subject_rows": per_subject,
        "details": details,
    }
    (output / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results saved to {output}")
    return rows, details, summary, output


def main() -> None:
    cli = build_parser().parse_args()
    run_experiment(cli)


if __name__ == "__main__":
    main()
