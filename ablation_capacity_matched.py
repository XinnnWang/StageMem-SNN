#!/usr/bin/env python3
"""Three-seed capacity and equal-dimensional controls for joint StageMem readout.

This runner compares, on identical subject/seed/fold splits:

1. global_rate_linear: conventional full-window firing rate + linear head;
2. global_rate_matched_mlp: the same firing-rate feature with a stronger MLP
   whose classifier parameter count is matched to StageMem's linear head;
3. membrane_only: full-window membrane mean + linear head;
4. repeated_global_membrane: K identical global-rate blocks + membrane mean;
5. shuffled_phase_membrane: non-contiguous random time bins + membrane mean;
6. stagemem: contiguous stage-wise spike rates + membrane mean + linear head.

Controls 4--6 have identical feature dimensionality and exactly the same linear
classifier parameter count.  Control 5 uses one fixed time-index permutation
for both training and test, so it destroys contiguous stage organisation without
changing the number of time samples assigned to each bin.

The experiment uses the project's pooled within-subject stratified CV protocol.
It intentionally does not implement or claim the official BCI session hold-out
protocol. Folds and seeds are averaged within subject before paired inference.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

import cv5
from experiment_profiles import get_best_config


@dataclass(frozen=True)
class CapacityConfig:
    name: str
    readout: str
    classifier_head: str
    role: str


CONFIGS = {
    "global_rate_linear": CapacityConfig(
        "global_rate_linear", "mean", "linear", "capacity_control"
    ),
    "global_rate_matched_mlp": CapacityConfig(
        "global_rate_matched_mlp", "mean", "stagemem_matched_mlp",
        "capacity_control",
    ),
    "membrane_only": CapacityConfig(
        "membrane_only", "membrane_only", "linear", "component_control"
    ),
    "repeated_global_membrane": CapacityConfig(
        "repeated_global_membrane", "repeated_global_membrane", "linear",
        "joint_structure_control",
    ),
    "shuffled_phase_membrane": CapacityConfig(
        "shuffled_phase_membrane", "shuffled_phase_membrane", "linear",
        "joint_structure_control",
    ),
    "stagemem": CapacityConfig(
        "stagemem", "phase_membrane", "linear", "reference"
    ),
}
SUITES = {
    "capacity": (
        "global_rate_linear", "global_rate_matched_mlp", "stagemem"
    ),
    "equal_dim": (
        "membrane_only", "repeated_global_membrane",
        "shuffled_phase_membrane", "stagemem",
    ),
    "all": tuple(CONFIGS),
}
REFERENCE = "stagemem"


def _base_args(overrides: dict):
    ns = cv5.build_arg_parser().parse_args([])
    for key, value in overrides.items():
        setattr(ns, key, value)
    cv5.finalize_args(ns)
    return ns


def _subject_means(rows: list) -> dict[int, float]:
    grouped: dict[int, list[float]] = {}
    for row in rows:
        grouped.setdefault(int(row.subject), []).append(float(row.accuracy))
    return {subject: float(np.mean(values)) for subject, values in sorted(grouped.items())}


def _validate_pairing(rows_by_config: dict[str, list]) -> None:
    expected = None
    for name, rows in rows_by_config.items():
        keys = [(int(r.subject), int(r.seed), int(r.fold)) for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{name} contains duplicate subject/seed/fold rows.")
        current = set(keys)
        if expected is None:
            expected = current
        elif current != expected:
            raise ValueError(
                f"{name} does not share identical subject/seed/fold splits with the controls."
            )


def _rank_biserial(diff: np.ndarray) -> float:
    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def _cohens_dz(diff: np.ndarray) -> float:
    if diff.size < 2:
        return float("nan")
    sd = float(np.std(diff, ddof=1))
    if sd <= 1e-12:
        return 0.0 if abs(float(diff.mean())) <= 1e-12 else math.copysign(float("inf"), float(diff.mean()))
    return float(diff.mean() / sd)


def _wilcoxon(diff: np.ndarray) -> tuple[float, float]:
    if np.all(np.abs(diff) <= 1e-12):
        return 0.0, 1.0
    result = wilcoxon(
        diff, zero_method="wilcox", alternative="two-sided", method="auto"
    )
    return float(result.statistic), float(result.pvalue)


def _bootstrap_mean_ci(diff: np.ndarray, rng: np.random.Generator,
                       iterations: int) -> tuple[float, float]:
    indices = rng.integers(0, diff.size, size=(iterations, diff.size))
    means = diff[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _holm(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _comparison_family(control: str) -> str:
    if control in {"global_rate_linear", "global_rate_matched_mlp"}:
        return "capacity"
    if control in {"repeated_global_membrane", "shuffled_phase_membrane"}:
        return "joint_structure"
    return "exploratory_component"


def _write_statistics(parent: Path, rows_by_config: dict[str, list],
                      bootstrap_seed: int, bootstrap_iterations: int) -> None:
    _validate_pairing(rows_by_config)
    means = {name: _subject_means(rows) for name, rows in rows_by_config.items()}
    subjects = sorted(means[REFERENCE])

    subject_rows = []
    for subject in subjects:
        record = {"subject": subject}
        record.update({name: means[name][subject] for name in means})
        subject_rows.append(record)

    reference = np.asarray([means[REFERENCE][s] for s in subjects], dtype=float)
    comparisons = []
    rng = np.random.default_rng(bootstrap_seed)
    for control in (name for name in rows_by_config if name != REFERENCE):
        values = np.asarray([means[control][s] for s in subjects], dtype=float)
        diff = reference - values
        family = _comparison_family(control)
        statistic, p_value = _wilcoxon(diff)
        ci_low, ci_high = _bootstrap_mean_ci(diff, rng, bootstrap_iterations)
        comparisons.append({
            "reference": REFERENCE,
            "control": control,
            "comparison_family": family,
            "planned_family": family != "exploratory_component",
            "n_subjects": len(subjects),
            "n_nonzero_pairs": int(np.sum(np.abs(diff) > 1e-12)),
            "reference_mean_accuracy": float(reference.mean()),
            "control_mean_accuracy": float(values.mean()),
            "mean_difference_percentage_points": float(100.0 * diff.mean()),
            "wins": int(np.sum(diff > 1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
            "wilcoxon_statistic": statistic,
            "wilcoxon_p_raw": p_value,
            "rank_biserial": _rank_biserial(diff),
            "cohens_dz": _cohens_dz(diff),
            "bootstrap_mean_difference_ci95_low_percentage_points": 100.0 * ci_low,
            "bootstrap_mean_difference_ci95_high_percentage_points": 100.0 * ci_high,
        })

    for family in ("capacity", "joint_structure"):
        family_rows = [r for r in comparisons if r["comparison_family"] == family]
        adjusted = _holm([r["wilcoxon_p_raw"] for r in family_rows])
        for row, value in zip(family_rows, adjusted):
            row["wilcoxon_p_holm_within_family"] = float(value)
    for row in comparisons:
        row.setdefault("wilcoxon_p_holm_within_family", "")

    _write_csv(parent / "subject_level_accuracy.csv", subject_rows)
    _write_csv(parent / "paired_statistics.csv", comparisons)
    payload = {
        "statistical_unit": "subject",
        "aggregation": "folds and seeds averaged within subject",
        "fold_or_seed_rows_are_not_independent": True,
        "comparison_direction": "stagemem minus control",
        "test": "paired two-sided Wilcoxon signed-rank test",
        "multiple_comparison_correction": (
            "Holm is applied separately within the capacity and joint_structure "
            "families; membrane_only is explicitly exploratory."
        ),
        "subject_level_accuracy": subject_rows,
        "bootstrap": {
            "unit": "subject",
            "iterations": bootstrap_iterations,
            "seed": bootstrap_seed,
            "quantity": "mean paired accuracy difference",
        },
        "comparisons": comparisons,
    }
    (parent / "paired_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nSubject-level paired statistics (stagemem - control)")
    print(f"{'control':<27}{'delta(pt)':>10}{'W/T/L':>10}{'p raw':>11}{'p Holm':>11}{'r_rb':>9}{'dz':>9}")
    for row in comparisons:
        outcome = f"{row['wins']}/{row['ties']}/{row['losses']}"
        p_holm = row["wilcoxon_p_holm_within_family"]
        p_holm_text = "expl." if p_holm == "" else f"{p_holm:.5f}"
        print(
            f"{row['control']:<27}{row['mean_difference_percentage_points']:>10.3f}"
            f"{outcome:>10}{row['wilcoxon_p_raw']:>11.5f}{p_holm_text:>11}"
            f"{row['rank_biserial']:>9.3f}{row['cohens_dz']:>9.3f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Three-seed StageMem versus parameter-matched global-rate control."
    )
    parser.add_argument("--dataset", choices=["all", "bciiv2a", "bciiv2b"], default="all")
    parser.add_argument(
        "--suite", choices=list(SUITES), default="equal_dim",
        help=(
            "equal_dim (recommended) tests the joint-readout structure; capacity "
            "tests a parameter-matched global-rate MLP; all runs both families."
        ),
    )
    parser.add_argument("--subjects", default="1-9")
    parser.add_argument("--seeds", "--seed", dest="seeds", default="2025,2026,2027")
    parser.add_argument("--n_splits", "--folds", dest="n_splits", type=int, default=5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--data_dir_2a", default=None)
    parser.add_argument("--data_dir_2b", default=None)
    parser.add_argument("--result_dir", default="./results_capacity_matched")
    parser.add_argument(
        "--readout_shuffle_seed", type=int, default=314159,
        help="Fixed time-to-bin permutation used by shuffled_phase_membrane.",
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=20250911)
    parser.add_argument("--dry_run", action="store_true")
    return parser


def _data_dir(args, dataset: str):
    if args.data_dir:
        return args.data_dir
    return args.data_dir_2a if dataset == "bciiv2a" else args.data_dir_2b


def run_dataset(args, dataset: str) -> None:
    if args.bootstrap < 1:
        raise ValueError("--bootstrap must be >= 1")
    profile = get_best_config(dataset)
    configs = [CONFIGS[name] for name in SUITES[args.suite]]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parent = Path(args.result_dir) / f"{dataset}_capacity_matched_{timestamp}"
    print(
        f"{dataset}: pooled within-subject CV{args.n_splits}; subjects={args.subjects}; "
        f"seeds={args.seeds}; phase_k={profile.phase_k}; beta={profile.beta}"
    )
    print("  This is not the official BCI session hold-out protocol.")
    if args.dry_run:
        print("  configs=" + ",".join(cfg.name for cfg in configs))
        print(f"  readout_shuffle_seed={args.readout_shuffle_seed}")
        return

    parent.mkdir(parents=True, exist_ok=True)
    shared = {
        "dataset": dataset,
        "model": "stagemem",
        "subjects": args.subjects,
        "seeds": args.seeds,
        "n_splits": args.n_splits,
        "phase_k": profile.phase_k,
        "epoch": profile.epoch,
        "beta": profile.beta,
        "patience": profile.patience,
        "batch_size": profile.batch_size,
        "early_stopping": profile.early_stopping,
        "early_stopping_min_delta": profile.early_stopping_min_delta,
        "stage2_epoch": profile.stage2_epoch,
        "stage2_lr": profile.stage2_lr,
        "stage2_stop_rule": profile.stage2_stop_rule,
        "device": args.device,
        "data_dir": _data_dir(args, dataset),
        "result_dir": str(parent),
        "neuron": "alif",
        "alif_backend": "cupy",
        "csp_init": True,
        "temporal_enc": "original",
        "subject_adaptive_phase_k": False,
        "readout_shuffle_seed": args.readout_shuffle_seed,
    }
    device_args = _base_args(shared)
    cv5.setup_device(device_args)

    rows_by_config = {}
    parameter_rows = []
    for cfg in configs:
        ns = _base_args({
            **shared,
            "readout": cfg.readout,
            "classifier_head": cfg.classifier_head,
            "tag": cfg.name,
        })
        ns.torch_device = device_args.torch_device
        print("\n" + "=" * 80)
        print(
            f"Config={cfg.name} | readout={cfg.readout} | head={cfg.classifier_head} | "
            f"seeds={ns.seeds_list} | folds={ns.n_splits}"
        )
        print("=" * 80)
        rows, _, summary, _ = cv5.run_cv(ns)
        rows_by_config[cfg.name] = rows
        parameter_rows.append({
            "config": cfg.name,
            "readout": cfg.readout,
            "classifier_head": cfg.classifier_head,
            "role": cfg.role,
            "total_trainable_parameters": int(summary["params"]),
        })

    stagemem_params = next(
        row["total_trainable_parameters"] for row in parameter_rows if row["config"] == REFERENCE
    )
    for row in parameter_rows:
        row["parameter_difference_vs_stagemem"] = (
            row["total_trainable_parameters"] - stagemem_params
        )
    _write_csv(parent / "parameter_budget.csv", parameter_rows)
    _write_statistics(
        parent, rows_by_config, args.bootstrap_seed, args.bootstrap
    )

    manifest = {
        "dataset": dataset,
        "protocol": (
            "available arrays pooled within each subject, followed by stratified CV; "
            "not the official BCI session hold-out protocol"
        ),
        "subjects": device_args.subjects_list,
        "seeds": device_args.seeds_list,
        "folds": device_args.n_splits,
        "statistical_unit": "subject",
        "suite": args.suite,
        "configs": [cfg.__dict__ for cfg in configs],
        "readout_shuffle_seed": args.readout_shuffle_seed,
        "bootstrap_iterations": args.bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "parameter_budget": parameter_rows,
        "training_budget_shared_across_configs": True,
        "equal_dimensional_controls": [
            "repeated_global_membrane", "shuffled_phase_membrane", "stagemem"
        ],
        "multiplicity_families": {
            "capacity": ["global_rate_linear", "global_rate_matched_mlp"],
            "joint_structure": [
                "repeated_global_membrane", "shuffled_phase_membrane"
            ],
            "exploratory_component": ["membrane_only"],
        },
    }
    (parent / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nResults saved to: {parent}")


def main() -> None:
    args = build_parser().parse_args()
    datasets = ("bciiv2a", "bciiv2b") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        run_dataset(args, dataset)


if __name__ == "__main__":
    main()
