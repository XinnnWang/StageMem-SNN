#!/usr/bin/env python3
"""First-round Phase-Membrane readout ablation with subject-level statistics.

The four configurations are trained with identical subject/seed/fold splits:

    mean | phase_only | membrane_only | phase_membrane

Statistical unit
----------------
The 9 subjects, not the 9 x 5 x 3 fold rows, are the independent statistical
units. For every configuration this script first averages accuracy over folds
and seeds within each subject. It then compares the complete phase_membrane
readout with each control using a paired, two-sided Wilcoxon signed-rank test.

Reported effect sizes are the paired rank-biserial correlation (primary,
aligned with Wilcoxon) and Cohen's dz (secondary). Positive values mean that
phase_membrane is better. Raw p-values and Holm-adjusted p-values are saved.

Examples
--------
    python ablation_readout_round1.py --dataset bciiv2a --device 0
    python ablation_readout_round1.py --dataset bciiv2b --device 0
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

import cv5
from experiment_profiles import get_best_config


READOUTS = ("mean", "phase_only", "membrane_only", "phase_membrane")
REFERENCE = "phase_membrane"


def _base_args(overrides: dict):
    ns = cv5.build_arg_parser().parse_args([])
    for key, value in overrides.items():
        setattr(ns, key, value)
    cv5.finalize_args(ns)
    return ns


def _key(row) -> tuple[int, int, int]:
    return int(row.subject), int(row.seed), int(row.fold)


def _validate_pairing(rows_by_config: dict[str, list]) -> None:
    """Fail rather than silently compare different CV splits."""
    key_sets = {}
    for name, rows in rows_by_config.items():
        keys = [_key(row) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{name} contains duplicate (subject, seed, fold) rows.")
        key_sets[name] = set(keys)
    reference_keys = key_sets[REFERENCE]
    for name, keys in key_sets.items():
        if keys != reference_keys:
            missing = sorted(reference_keys - keys)[:10]
            extra = sorted(keys - reference_keys)[:10]
            raise ValueError(
                f"Unpaired results for {name}: missing={missing}, extra={extra}. "
                "All configurations must use identical subjects, seeds and folds."
            )


def _subject_means(rows: list) -> dict[int, float]:
    values: dict[int, list[float]] = {}
    for row in rows:
        values.setdefault(int(row.subject), []).append(float(row.accuracy))
    return {subject: float(np.mean(accs)) for subject, accs in sorted(values.items())}


def _rank_biserial(differences: np.ndarray) -> float:
    """Paired rank-biserial correlation; positive means reference is better."""
    nonzero = differences[np.abs(differences) > 1e-12]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    w_pos = float(ranks[nonzero > 0].sum())
    w_neg = float(ranks[nonzero < 0].sum())
    return (w_pos - w_neg) / (w_pos + w_neg)


def _cohens_dz(differences: np.ndarray) -> float:
    if differences.size < 2:
        return float("nan")
    sd = float(np.std(differences, ddof=1))
    if sd <= 1e-12:
        return 0.0 if abs(float(np.mean(differences))) <= 1e-12 else math.copysign(float("inf"), float(np.mean(differences)))
    return float(np.mean(differences) / sd)


def _wilcoxon_p(differences: np.ndarray) -> float:
    if np.all(np.abs(differences) <= 1e-12):
        return 1.0
    result = wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )
    return float(result.pvalue)


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down family-wise error correction."""
    n = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (n - rank) * float(p_values[index]))
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def compute_statistics(rows_by_config: dict[str, list]) -> tuple[list[dict], list[dict]]:
    _validate_pairing(rows_by_config)
    means = {name: _subject_means(rows) for name, rows in rows_by_config.items()}
    subjects = sorted(means[REFERENCE])

    subject_rows = []
    for subject in subjects:
        row = {"subject": subject}
        for name in READOUTS:
            row[name] = means[name][subject]
        subject_rows.append(row)

    comparisons = []
    ref = np.asarray([means[REFERENCE][s] for s in subjects], dtype=float)
    for control in READOUTS:
        if control == REFERENCE:
            continue
        ctrl = np.asarray([means[control][s] for s in subjects], dtype=float)
        diff = ref - ctrl
        tolerance = 1e-12
        comparisons.append({
            "reference": REFERENCE,
            "control": control,
            "n_subjects": len(subjects),
            "reference_mean_accuracy": float(ref.mean()),
            "control_mean_accuracy": float(ctrl.mean()),
            "mean_difference": float(diff.mean()),
            "mean_difference_percentage_points": float(100.0 * diff.mean()),
            "wins": int(np.sum(diff > tolerance)),
            "ties": int(np.sum(np.abs(diff) <= tolerance)),
            "losses": int(np.sum(diff < -tolerance)),
            "wilcoxon_p_raw": _wilcoxon_p(diff),
            "rank_biserial": _rank_biserial(diff),
            "cohens_dz": _cohens_dz(diff),
        })

    adjusted = _holm_adjust([row["wilcoxon_p_raw"] for row in comparisons])
    for row, p_adjusted in zip(comparisons, adjusted):
        row["wilcoxon_p_holm"] = float(p_adjusted)
    return subject_rows, comparisons


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_statistics(parent: Path, rows_by_config: dict[str, list]) -> None:
    subject_rows, comparisons = compute_statistics(rows_by_config)
    _write_csv(parent / "subject_level_accuracy.csv", subject_rows)
    _write_csv(parent / "paired_statistics.csv", comparisons)
    payload = {
        "statistical_unit": "subject",
        "aggregation": "mean accuracy over folds and seeds within each subject",
        "independent_sample_size": len(subject_rows),
        "fold_rows_are_not_independent_samples": True,
        "test": "paired two-sided Wilcoxon signed-rank test",
        "primary_effect_size": "paired rank-biserial correlation",
        "positive_effect_means": "phase_membrane is better",
        "multiple_comparison_correction": "Holm correction over the three control comparisons",
        "subject_level_accuracy": subject_rows,
        "comparisons": comparisons,
    }
    (parent / "paired_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nSubject-level paired statistics (phase_membrane - control)")
    print(f"{'control':<18}{'delta(pt)':>10}{'W/T/L':>10}{'p raw':>11}{'p Holm':>11}{'r_rb':>9}{'dz':>9}")
    for row in comparisons:
        record = f"{row['wins']}/{row['ties']}/{row['losses']}"
        print(
            f"{row['control']:<18}{row['mean_difference_percentage_points']:>10.3f}"
            f"{record:>10}{row['wilcoxon_p_raw']:>11.5f}{row['wilcoxon_p_holm']:>11.5f}"
            f"{row['rank_biserial']:>9.3f}{row['cohens_dz']:>9.3f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Four-readout CV ablation using each dataset's best-known profile. "
            "Explicit values override the profile."
        )
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "bciiv2a", "bciiv2b"],
        help="Default runs 2a then 2b.",
    )
    parser.add_argument("--subjects", default="1-9")
    parser.add_argument("--seeds", "--seed", dest="seeds", default="2025,2026,2027")
    parser.add_argument("--n_splits", "--folds", dest="n_splits", type=int, default=5)
    parser.add_argument("--phase_k", type=int, default=None)
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--early_stopping_min_delta", type=float, default=None)
    parser.add_argument("--stage2_epoch", type=int, default=None)
    parser.add_argument("--stage2_lr", type=float, default=None)
    parser.add_argument(
        "--stage2_stop_rule",
        choices=["baseline", "fixed"],
        default=None,
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--data_dir_2a", default=None)
    parser.add_argument("--data_dir_2b", default=None)
    parser.add_argument("--result_dir", default="./results_readout_dataset_best")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def _resolved_ablation_config(args, dataset: str) -> dict:
    profile = get_best_config(dataset)
    return {
        "phase_k": profile.phase_k if args.phase_k is None else args.phase_k,
        "epoch": profile.epoch if args.epoch is None else args.epoch,
        "beta": profile.beta if args.beta is None else args.beta,
        "patience": profile.patience if args.patience is None else args.patience,
        "batch_size": (
            profile.batch_size if args.batch_size is None else args.batch_size
        ),
        "early_stopping_min_delta": (
            profile.early_stopping_min_delta
            if args.early_stopping_min_delta is None
            else args.early_stopping_min_delta
        ),
        "stage2_epoch": (
            profile.stage2_epoch
            if args.stage2_epoch is None
            else args.stage2_epoch
        ),
        "stage2_lr": (
            profile.stage2_lr if args.stage2_lr is None else args.stage2_lr
        ),
        "stage2_stop_rule": (
            profile.stage2_stop_rule
            if args.stage2_stop_rule is None
            else args.stage2_stop_rule
        ),
    }


def _dataset_data_dir(args, dataset: str):
    if args.data_dir:
        return args.data_dir
    return args.data_dir_2a if dataset == "bciiv2a" else args.data_dir_2b


def run_dataset(args, dataset: str) -> None:
    config = _resolved_ablation_config(args, dataset)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parent = (
        Path(args.result_dir)
        / f"{dataset}_readout_dataset_best_{timestamp}"
    )

    print(
        f"{dataset}: epoch={config['epoch']}, phase_k={config['phase_k']}, "
        f"beta={config['beta']}, patience={config['patience']}, "
        f"batch_size={config['batch_size']}, "
        f"stage2={config['stage2_epoch']}@{config['stage2_lr']} "
        f"({config['stage2_stop_rule']})"
    )
    if args.dry_run:
        print(f"  readouts={','.join(READOUTS)}; subjects={args.subjects}; "
              f"seeds={args.seeds}; folds={args.n_splits}")
        return

    parent.mkdir(parents=True, exist_ok=True)
    shared = {
        "dataset": dataset,
        "model": "stagemem",
        "subjects": args.subjects,
        "seeds": args.seeds,
        "n_splits": args.n_splits,
        "phase_k": config["phase_k"],
        "epoch": config["epoch"],
        "beta": config["beta"],
        "patience": config["patience"],
        "batch_size": config["batch_size"],
        "early_stopping": True,
        "early_stopping_min_delta": config["early_stopping_min_delta"],
        "stage2_epoch": config["stage2_epoch"],
        "stage2_lr": config["stage2_lr"],
        "stage2_stop_rule": config["stage2_stop_rule"],
        "device": args.device,
        "data_dir": _dataset_data_dir(args, dataset),
        "result_dir": str(parent),
        "neuron": "alif",
        "alif_backend": "cupy",
        "csp_init": True,
        "temporal_enc": "original",
        "subject_adaptive_phase_k": False,
    }

    device_args = _base_args(shared)
    cv5.setup_device(device_args)
    rows_by_config = {}
    manifest = {
        "dataset": dataset,
        "profile": "dataset_best",
        "readouts": list(READOUTS),
        "subjects": device_args.subjects_list,
        "seeds": device_args.seeds_list,
        "n_splits": device_args.n_splits,
        **config,
        "statistical_unit": "subject",
        "all_readouts_use_identical_training_budget": True,
    }
    (parent / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for readout in READOUTS:
        ns = _base_args({**shared, "readout": readout, "tag": readout})
        ns.torch_device = device_args.torch_device
        print("\n" + "=" * 80)
        print(
            f"Readout={readout} | dataset={ns.dataset} | "
            f"subjects={ns.subjects_list} | seeds={ns.seeds_list} | "
            f"folds={ns.n_splits} | phase_k={ns.phase_k} | "
            f"stage2={ns.stage2_epoch}"
        )
        print("=" * 80)
        rows, _, _, _ = cv5.run_cv(ns)
        rows_by_config[readout] = rows

    _write_statistics(parent, rows_by_config)
    print(f"\nResults saved to: {parent}")


def main() -> None:
    args = build_parser().parse_args()
    datasets = (
        ("bciiv2a", "bciiv2b")
        if args.dataset == "all"
        else (args.dataset,)
    )
    for dataset in datasets:
        run_dataset(args, dataset)


if __name__ == "__main__":
    main()
