"""Parameter-free source-domain generalization utilities for StageMem.

The utilities in this module change the *training objective only*.  They add no
trainable parameters and are not executed during validation or inference.

For LOSO, the source-domain id is the source subject.  For SHU, where only
Session 1 is available for training, class-stratified temporal blocks of
Session 1 act as source pseudo-domains.  The objective is

    mean_d R_d + lambda_vrex Var_d(R_d) + lambda_coral CORAL({z_d}),

where R_d is the cross-entropy risk of domain d and z is the feature vector
entering the classifier.  The classifier-input features are captured with a
forward pre-hook; the model architecture and state_dict remain unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler


@dataclass
class DGEpochStats:
    loss: float
    accuracy: float
    erm: float
    vrex: float
    coral: float
    vrex_weight: float
    coral_weight: float
    n_domains_seen: int


class ClassifierFeatureTap:
    """Capture the tensor entering a model's final classifier.

    StageMem exposes ``Classify``. A few generic fallback names are accepted so
    the utility remains testable. A hook adds no parameters or inference work.
    """

    _NAMES = ("Classify", "classifier", "fc", "head")

    def __init__(self, model: nn.Module):
        self.features: torch.Tensor | None = None
        module = None
        for name in self._NAMES:
            candidate = getattr(model, name, None)
            if isinstance(candidate, nn.Module):
                module = candidate
                break
        if module is None:
            raise ValueError(
                "Could not locate a final classifier module. Expected one of: "
                + ", ".join(self._NAMES)
            )
        self._handle = module.register_forward_pre_hook(self._capture)

    def _capture(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        if not inputs:
            raise RuntimeError("Classifier pre-hook received no input tensor.")
        self.features = inputs[0]

    def close(self) -> None:
        self._handle.remove()

    def __enter__(self) -> "ClassifierFeatureTap":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def class_stratified_temporal_domains(
    labels: np.ndarray,
    n_domains: int,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Build label-balanced temporal pseudo-domains.

    Trials of each class are ordered by their original Session-1 position and
    split into the same number of temporal blocks.  Corresponding class blocks
    are merged, so every pseudo-domain contains all classes whenever the data
    permit.  Only source labels are used.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.size == 0:
        raise ValueError("Cannot create pseudo-domains for an empty label array.")
    n_domains = int(n_domains)
    if n_domains < 2:
        raise ValueError("n_domains must be >= 2 for domain generalization.")
    if positions is None:
        positions = np.arange(labels.size, dtype=np.int64)
    positions = np.asarray(positions, dtype=np.int64).reshape(-1)
    if positions.shape != labels.shape:
        raise ValueError("positions and labels must have the same shape.")

    domains = np.full(labels.size, -1, dtype=np.int64)
    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        class_indices = class_indices[np.argsort(positions[class_indices], kind="stable")]
        chunks = np.array_split(class_indices, n_domains)
        for domain_id, chunk in enumerate(chunks):
            domains[chunk] = domain_id
    if np.any(domains < 0):
        raise RuntimeError("Pseudo-domain construction left unassigned trials.")
    return domains


class DomainBalancedBatchSampler(Sampler[list[int]]):
    """Sample an equal number of examples from each source domain per batch."""

    def __init__(
        self,
        domain_ids: np.ndarray,
        batch_size: int,
        seed: int,
        drop_last: bool = True,
    ):
        self.domain_ids = np.asarray(domain_ids, dtype=np.int64).reshape(-1)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.domains = sorted(int(x) for x in np.unique(self.domain_ids))
        if len(self.domains) < 2:
            raise ValueError("DG batches require at least two source domains.")
        if self.batch_size < len(self.domains):
            raise ValueError(
                f"batch_size={self.batch_size} is smaller than the number of "
                f"domains={len(self.domains)}."
            )
        self.positions = {
            domain: torch.as_tensor(
                np.flatnonzero(self.domain_ids == domain), dtype=torch.long
            )
            for domain in self.domains
        }
        if any(len(indices) == 0 for indices in self.positions.values()):
            raise ValueError("Every source domain must contain at least one sample.")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.domain_ids) // self.batch_size
        return int(math.ceil(len(self.domain_ids) / self.batch_size))

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 10007)
        n_domains = len(self.domains)
        for batch_index in range(len(self)):
            current_size = self.batch_size
            if not self.drop_last and batch_index == len(self) - 1:
                current_size = len(self.domain_ids) - batch_index * self.batch_size
            slots = [slot % n_domains for slot in range(current_size)]
            slots = [slots[i] for i in torch.randperm(current_size, generator=generator)]
            batch: list[int] = []
            for slot in slots:
                pool = self.positions[self.domains[slot]]
                choice = int(torch.randint(0, len(pool), (1,), generator=generator).item())
                batch.append(int(pool[choice]))
            yield batch


def scheduled_weight(base_weight: float, epoch: int, warmup: int, ramp: int) -> float:
    base_weight = max(float(base_weight), 0.0)
    if epoch <= int(warmup):
        return 0.0
    if int(ramp) <= 0:
        return base_weight
    progress = min(max((epoch - int(warmup)) / float(ramp), 0.0), 1.0)
    return base_weight * progress


def _per_sample_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_fn: nn.CrossEntropyLoss,
) -> torch.Tensor:
    return F.cross_entropy(
        logits,
        labels,
        weight=loss_fn.weight,
        ignore_index=loss_fn.ignore_index,
        reduction="none",
        label_smoothing=float(getattr(loss_fn, "label_smoothing", 0.0)),
    )


def weighted_domain_risks(
    logits: torch.Tensor,
    labels: torch.Tensor,
    domain_ids: torch.Tensor,
    loss_fn: nn.CrossEntropyLoss,
    domain_weights: dict[int, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weighted ERM, per-domain risks, and normalized domain weights.

    Exact-domain batches still contain every source subject.  When
    ``domain_weights`` is provided, only the objective contribution changes;
    no source is silently removed unless the caller explicitly applies top-k.
    """
    sample_losses = _per_sample_cross_entropy(logits, labels, loss_fn)
    risks = []
    domains = []
    for domain in torch.unique(domain_ids, sorted=True):
        mask = domain_ids == domain
        if bool(mask.any()):
            risks.append(sample_losses[mask].mean())
            domains.append(int(domain.detach().cpu().item()))
    if len(risks) < 2:
        raise ValueError("A DG batch must contain at least two domains.")
    risk_tensor = torch.stack(risks)
    if domain_weights is None:
        weight_tensor = torch.full_like(risk_tensor, 1.0 / len(risks))
    else:
        raw = [float(domain_weights.get(domain, 0.0)) for domain in domains]
        weight_tensor = risk_tensor.new_tensor(raw)
        if not bool(torch.isfinite(weight_tensor).all()) or float(weight_tensor.sum()) <= 0.0:
            raise ValueError("Domain weights must contain positive finite mass.")
        weight_tensor = weight_tensor / weight_tensor.sum()
    erm = torch.sum(weight_tensor * risk_tensor)
    return erm, risk_tensor, weight_tensor


def equal_domain_risks(
    logits: torch.Tensor,
    labels: torch.Tensor,
    domain_ids: torch.Tensor,
    loss_fn: nn.CrossEntropyLoss,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible uniform-domain risk helper."""
    erm, risks, _ = weighted_domain_risks(
        logits, labels, domain_ids, loss_fn, domain_weights=None
    )
    return erm, risks


def coral_penalty(
    features: torch.Tensor,
    domain_ids: torch.Tensor,
    domain_weights: dict[int, float] | None = None,
) -> torch.Tensor:
    """Pairwise mean/covariance alignment on normalized classifier features.

    With similarity weighting, pair penalties are softly weighted by the
    product of the two source-subject weights. Uniform behavior is unchanged.
    """
    if features.ndim > 2:
        features = features.flatten(start_dim=1)
    if features.ndim != 2:
        raise ValueError(f"Expected features [B,F], got {tuple(features.shape)}")
    # Functional layer normalization avoids scale domination and adds no state.
    features = F.layer_norm(features, (features.shape[1],))
    stats: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for domain in torch.unique(domain_ids, sorted=True):
        values = features[domain_ids == domain]
        if values.shape[0] < 2:
            continue
        mean = values.mean(dim=0)
        centered = values - mean
        covariance = centered.transpose(0, 1) @ centered / float(values.shape[0] - 1)
        stats.append((int(domain.detach().cpu().item()), mean, covariance))
    if len(stats) < 2:
        return features.new_zeros(())
    penalties = []
    pair_weights = []
    feature_dim = float(features.shape[1])
    for left in range(len(stats)):
        for right in range(left + 1, len(stats)):
            domain_left, mean_left, cov_left = stats[left]
            domain_right, mean_right, cov_right = stats[right]
            mean_loss = (mean_left - mean_right).pow(2).mean()
            covariance_loss = (cov_left - cov_right).pow(2).sum() / (4.0 * feature_dim * feature_dim)
            penalties.append(mean_loss + covariance_loss)
            if domain_weights is None:
                pair_weights.append(1.0)
            else:
                pair_weights.append(
                    max(float(domain_weights.get(domain_left, 0.0)), 0.0)
                    * max(float(domain_weights.get(domain_right, 0.0)), 0.0)
                )
    penalty_tensor = torch.stack(penalties)
    weight_tensor = penalty_tensor.new_tensor(pair_weights)
    if float(weight_tensor.sum()) <= 0.0:
        return penalty_tensor.mean()
    weight_tensor = weight_tensor / weight_tensor.sum()
    return torch.sum(weight_tensor * penalty_tensor)


def run_domain_generalization_epoch(
    net: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.CrossEntropyLoss,
    device: torch.device,
    *,
    epoch: int,
    vrex_weight: float,
    coral_weight: float,
    warmup_epochs: int,
    ramp_epochs: int,
    objective: str = "vrex_coral",
    grad_clip: float = 0.0,
    freeze_params: set[str] | None = None,
    args_ref=None,
    reset_state=None,
    domain_weights: dict[int, float] | None = None,
    post_step_callback=None,
) -> DGEpochStats:
    """Train one epoch with uniform or softly weighted source-domain DG."""
    objective = str(objective).lower()
    if objective not in {"erm", "vrex", "coral", "vrex_coral"}:
        raise ValueError(f"Unknown DG objective: {objective}")
    use_vrex = objective in {"vrex", "vrex_coral"}
    use_coral = objective in {"coral", "vrex_coral"}
    current_vrex_weight = scheduled_weight(
        vrex_weight if use_vrex else 0.0, epoch, warmup_epochs, ramp_epochs
    )
    current_coral_weight = scheduled_weight(
        coral_weight if use_coral else 0.0, epoch, warmup_epochs, ramp_epochs
    )

    net.train()
    totals = {
        "loss": 0.0,
        "erm": 0.0,
        "vrex": 0.0,
        "coral": 0.0,
        "correct": 0,
        "samples": 0,
    }
    domains_seen: set[int] = set()
    with ClassifierFeatureTap(net) as tap:
        for batch in loader:
            if len(batch) < 3:
                raise ValueError("DG loader must return (x, y, domain_id).")
            x, y, domains = batch[:3]
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            domains = domains.to(device, non_blocking=True).long()
            domains_seen.update(int(x) for x in torch.unique(domains).detach().cpu().tolist())

            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            erm, risks, risk_weights = weighted_domain_risks(
                logits, y, domains, loss_fn, domain_weights=domain_weights
            )
            vrex = torch.sum(risk_weights * (risks - erm).pow(2))
            if tap.features is None:
                raise RuntimeError("Classifier feature hook did not capture features.")
            coral = coral_penalty(tap.features, domains, domain_weights=domain_weights)
            loss = erm + current_vrex_weight * vrex + current_coral_weight * coral

            if (
                getattr(net, "_gate_l1", None) is not None
                and getattr(args_ref, "gate_lambda", 0.0) > 0
            ):
                loss = loss + float(args_ref.gate_lambda) * net._gate_l1
            if (
                getattr(net, "_last_spike_rate", None) is not None
                and getattr(args_ref, "spike_reg", 0.0) > 0
            ):
                spike_rate = net._last_spike_rate
                target = float(getattr(args_ref, "spike_target", 0.15))
                loss = loss + float(args_ref.spike_reg) * (spike_rate - target).pow(2)

            loss.backward()
            if freeze_params:
                for parameter_name, parameter in net.named_parameters():
                    if parameter.grad is not None and parameter_name in freeze_params:
                        parameter.grad.zero_()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=float(grad_clip))
            optimizer.step()
            if post_step_callback is not None:
                # Per-step callbacks receive the just-updated model, e.g. ModelEMA.update.
                post_step_callback(net)
            if reset_state is not None:
                reset_state(net)

            batch_size = int(y.shape[0])
            totals["samples"] += batch_size
            totals["loss"] += float(loss.detach().cpu()) * batch_size
            totals["erm"] += float(erm.detach().cpu()) * batch_size
            totals["vrex"] += float(vrex.detach().cpu()) * batch_size
            totals["coral"] += float(coral.detach().cpu()) * batch_size
            totals["correct"] += int((logits.argmax(dim=1) == y).sum().item())

    samples = max(int(totals["samples"]), 1)
    return DGEpochStats(
        loss=float(totals["loss"] / samples),
        accuracy=float(totals["correct"] / samples),
        erm=float(totals["erm"] / samples),
        vrex=float(totals["vrex"] / samples),
        coral=float(totals["coral"] / samples),
        vrex_weight=float(current_vrex_weight),
        coral_weight=float(current_coral_weight),
        n_domains_seen=int(len(domains_seen)),
    )


class ExactDomainBatchSampler(Sampler[list[int]]):
    """Draw exactly ``samples_per_domain`` examples from every domain.

    Sampling is with replacement inside each domain.  This stabilises VREx and
    CORAL estimates in LOSO, where a legacy batch of 16 across eight subjects
    otherwise contains only about two examples per subject.
    """

    def __init__(
        self,
        domain_ids: np.ndarray,
        samples_per_domain: int,
        seed: int,
        steps_per_epoch: int | None = None,
    ) -> None:
        self.domain_ids = np.asarray(domain_ids, dtype=np.int64).reshape(-1)
        self.domains = sorted(int(value) for value in np.unique(self.domain_ids))
        if len(self.domains) < 2:
            raise ValueError("Exact domain batches require at least two domains.")
        self.samples_per_domain = int(samples_per_domain)
        if self.samples_per_domain < 2:
            raise ValueError(
                "samples_per_domain must be >= 2 so each CORAL covariance is defined."
            )
        self.seed = int(seed)
        self.epoch = 0
        self.positions = {
            domain: torch.as_tensor(
                np.flatnonzero(self.domain_ids == domain), dtype=torch.long
            )
            for domain in self.domains
        }
        if any(len(indices) == 0 for indices in self.positions.values()):
            raise ValueError("Every source domain must contain at least one sample.")
        effective_batch = self.effective_batch_size
        self.steps_per_epoch = (
            int(steps_per_epoch)
            if steps_per_epoch is not None and int(steps_per_epoch) > 0
            else max(1, int(math.ceil(len(self.domain_ids) / effective_batch)))
        )

    @property
    def effective_batch_size(self) -> int:
        return int(len(self.domains) * self.samples_per_domain)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.steps_per_epoch)

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 10007)
        for _ in range(self.steps_per_epoch):
            batch: list[int] = []
            for domain in self.domains:
                pool = self.positions[domain]
                picks = torch.randint(
                    0,
                    len(pool),
                    (self.samples_per_domain,),
                    generator=generator,
                )
                batch.extend(int(pool[index]) for index in picks.tolist())
            order = torch.randperm(len(batch), generator=generator).tolist()
            yield [batch[index] for index in order]


def class_weights_from_labels(labels: np.ndarray, power: float = 1.0) -> torch.Tensor:
    """Inverse-frequency class weights normalised to mean one."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    n_classes = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / counts) ** float(power)
    weights /= weights.mean()
    return torch.as_tensor(weights, dtype=torch.float32)


def binary_logit_margin(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("Binary threshold calibration requires logits [N,2].")
    return logits[:, 1] - logits[:, 0]


def binary_predictions(logits: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    return (binary_logit_margin(logits) >= float(threshold)).astype(np.int64)


def prediction_collapse_stats(
    prediction: np.ndarray,
    n_classes: int,
) -> dict[str, float | bool | list[int]]:
    prediction = np.asarray(prediction, dtype=np.int64).reshape(-1)
    counts = np.bincount(prediction, minlength=int(n_classes)).astype(np.int64)
    total = max(int(counts.sum()), 1)
    majority_fraction = float(counts.max() / total)
    probabilities = counts / total
    nonzero = probabilities[probabilities > 0]
    entropy = float(
        -(nonzero * np.log(nonzero)).sum() / max(np.log(n_classes), 1e-12)
    )
    return {
        "pred_class_counts": counts.tolist(),
        "prediction_majority_fraction": majority_fraction,
        "prediction_entropy_normalized": entropy,
        "collapsed_95pct": bool(majority_fraction >= 0.95),
        "missing_class": bool(np.any(counts == 0)),
    }


def select_binary_threshold(
    logits: np.ndarray,
    labels: np.ndarray,
    prior_penalty: float = 0.05,
    grid_size: int = 401,
) -> tuple[float, dict[str, float]]:
    """Calibrate one binary threshold using source validation labels only."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    margin = binary_logit_margin(logits)
    if labels.size != margin.size:
        raise ValueError("logits/labels length mismatch")
    low, high = np.quantile(margin, [0.01, 0.99])
    if not np.isfinite(low) or not np.isfinite(high) or low == high:
        candidates = np.asarray([0.0], dtype=np.float64)
    else:
        candidates = np.unique(
            np.concatenate(
                [
                    np.linspace(low, high, int(grid_size), dtype=np.float64),
                    np.asarray([0.0], dtype=np.float64),
                ]
            )
        )
    source_prior = float(labels.mean())
    best_threshold, best_score = 0.0, -float("inf")
    best_metrics: dict[str, float] = {}
    for threshold in candidates:
        prediction = (margin >= threshold).astype(np.int64)
        balanced = float(balanced_accuracy_score(labels, prediction))
        macro_f1 = float(
            f1_score(labels, prediction, average="macro", zero_division=0)
        )
        prior_gap = abs(float(prediction.mean()) - source_prior)
        score = 0.5 * (balanced + macro_f1) - float(prior_penalty) * prior_gap
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12
            and abs(float(threshold)) < abs(best_threshold)
        ):
            best_threshold = float(threshold)
            best_score = float(score)
            best_metrics = {
                "score": float(score),
                "balanced_accuracy": balanced,
                "f1_macro": macro_f1,
                "predicted_positive_rate": float(prediction.mean()),
                "source_positive_rate": source_prior,
                "prior_gap": prior_gap,
            }
    return best_threshold, best_metrics


def static_model_metrics(model: nn.Module) -> dict[str, float | int]:
    """Cheap parameter-only placeholder used by smoke tests with --skip_benchmark."""
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    model_size_kb = float(
        sum(p.numel() * p.element_size() for p in model.parameters()) / 1024.0
    )
    return {
        "trainable_parameters": trainable,
        "model_size_kb": model_size_kb,
        "macs": 0,
        "potential_acs": 0,
        "effective_acs": 0.0,
        "average_firing_rate": float("nan"),
        "energy_45nm_pj": float("nan"),
        "energy_45nm_uj": float("nan"),
        "latency_batch1_ms": float("nan"),
        "throughput_samples_s": float("nan"),
        "peak_vram_mb": float("nan"),
    }
