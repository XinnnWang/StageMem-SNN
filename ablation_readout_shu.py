#!/usr/bin/env python3
"""Four-readout SHU cross-session ablation under one aligned protocol.

All readouts use identical subjects, seeds, Session-1 split, Stage-1 budget,
Stage-2-off source-domain generalization, session-wise EA, and target sessions.
Accuracy is first averaged over
seeds and Sessions 2--5 within each subject; subjects are the independent
statistical units for paired Wilcoxon tests.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

import shu_cross_session
from experiment_profiles import get_best_config


READOUTS = ("mean", "phase_only", "membrane_only", "phase_membrane")
REFERENCE = "phase_membrane"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[np.abs(differences) > 1e-12]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def _cohens_dz(differences: np.ndarray) -> float:
    if differences.size < 2:
        return float("nan")
    sd = float(np.std(differences, ddof=1))
    mean = float(np.mean(differences))
    if sd <= 1e-12:
        return 0.0 if abs(mean) <= 1e-12 else math.copysign(float("inf"), mean)
    return mean / sd


def _wilcoxon_p(differences: np.ndarray) -> float:
    if np.all(np.abs(differences) <= 1e-12):
        return 1.0
    return float(
        wilcoxon(
            differences,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        ).pvalue
    )


def _holm(values: list[float]) -> list[float]:
    count = len(values)
    order = np.argsort(np.asarray(values, dtype=float))
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def _validate_pairing(rows_by_readout: dict[str, list[dict]]) -> None:
    key_sets: dict[str, set[tuple[int, int, int]]] = {}
    for readout, rows in rows_by_readout.items():
        keys = [
            (int(row["subject"]), int(row["seed"]), int(row["test_session"]))
            for row in rows
        ]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{readout} contains duplicate subject/seed/session rows.")
        key_sets[readout] = set(keys)
    reference = key_sets[REFERENCE]
    for readout, keys in key_sets.items():
        if keys != reference:
            raise ValueError(
                f"Unpaired SHU results for {readout}: "
                f"missing={sorted(reference - keys)[:10]}, "
                f"extra={sorted(keys - reference)[:10]}"
            )


def compute_statistics(
    rows_by_readout: dict[str, list[dict]],
) -> tuple[list[dict], list[dict], list[dict]]:
    _validate_pairing(rows_by_readout)
    session_rows: list[dict] = []
    subject_rows: list[dict] = []
    subjects = sorted(
        {int(row["subject"]) for row in rows_by_readout[REFERENCE]}
    )
    sessions = sorted(
        {int(row["test_session"]) for row in rows_by_readout[REFERENCE]}
    )

    subject_means: dict[str, dict[int, float]] = {name: {} for name in READOUTS}
    for subject in subjects:
        subject_record: dict = {"subject": subject}
        for readout in READOUTS:
            all_values = [
                float(row["accuracy"])
                for row in rows_by_readout[readout]
                if int(row["subject"]) == subject
            ]
            subject_means[readout][subject] = float(np.mean(all_values))
            subject_record[readout] = subject_means[readout][subject]
        subject_rows.append(subject_record)

        for session in sessions:
            record: dict = {"subject": subject, "test_session": session}
            for readout in READOUTS:
                values = [
                    float(row["accuracy"])
                    for row in rows_by_readout[readout]
                    if int(row["subject"]) == subject
                    and int(row["test_session"]) == session
                ]
                record[readout] = float(np.mean(values))
            session_rows.append(record)

    comparisons: list[dict] = []
    reference_values = np.asarray(
        [subject_means[REFERENCE][subject] for subject in subjects], dtype=float
    )
    for control in READOUTS:
        if control == REFERENCE:
            continue
        control_values = np.asarray(
            [subject_means[control][subject] for subject in subjects], dtype=float
        )
        difference = reference_values - control_values
        comparisons.append({
            "reference": REFERENCE,
            "control": control,
            "n_subjects": len(subjects),
            "aggregation": "mean over selected test sessions and seeds per subject",
            "reference_mean_accuracy": float(reference_values.mean()),
            "control_mean_accuracy": float(control_values.mean()),
            "mean_difference": float(difference.mean()),
            "mean_difference_percentage_points": float(100.0 * difference.mean()),
            "wins": int(np.sum(difference > 1e-12)),
            "ties": int(np.sum(np.abs(difference) <= 1e-12)),
            "losses": int(np.sum(difference < -1e-12)),
            "wilcoxon_p_raw": _wilcoxon_p(difference),
            "rank_biserial": _rank_biserial(difference),
            "cohens_dz": _cohens_dz(difference),
        })
    adjusted = _holm([row["wilcoxon_p_raw"] for row in comparisons])
    for row, value in zip(comparisons, adjusted):
        row["wilcoxon_p_holm"] = float(value)
    return session_rows, subject_rows, comparisons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SHU four-readout cross-session ablation aligned to cs.zip with 7-35 Hz data."
    )
    parser.add_argument("--data_dir", default="./data/shu/250Hz_7-35Hz")
    parser.add_argument("--subjects", default="1-25")
    parser.add_argument("--seeds", "--seed", dest="seeds", default=None)
    parser.add_argument("--test_sessions", default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--phase_k", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument(
        "--split_strategy", choices=["tail", "stratified"], default=None
    )
    parser.add_argument(
        "--standardize", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--stage2_epoch", type=int, default=None)
    parser.add_argument("--stage2_lr", type=float, default=None)
    parser.add_argument(
        "--stage2_stop_rule",
        choices=["reference", "fixed", "none"],
        default=None,
    )
    parser.add_argument("--alif_backend", choices=["cupy", "torch"], default="cupy")
    parser.add_argument(
        "--csp_init", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--benchmark_warmup", type=int, default=5)
    parser.add_argument("--benchmark_repeats", type=int, default=20)
    parser.add_argument("--result_dir", default="./results_shu_readout_ablation")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--nondeterministic", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def _make_shu_cli(args: argparse.Namespace, readout: str, result_dir: Path):
    cli = shu_cross_session.build_parser().parse_args([])
    for name in (
        "data_dir",
        "subjects",
        "seeds",
        "test_sessions",
        "device",
        "phase_k",
        "beta",
        "epoch",
        "patience",
        "batch_size",
        "lr",
        "val_ratio",
        "split_strategy",
        "standardize",
        "stage2_epoch",
        "stage2_lr",
        "stage2_stop_rule",
        "alif_backend",
        "csp_init",
        "benchmark_warmup",
        "benchmark_repeats",
        "verbose",
        "log_every",
        "nondeterministic",
    ):
        setattr(cli, name, getattr(args, name))
    cli.model = "stagemem"
    cli.readout = readout
    cli.result_dir = str(result_dir)
    return cli


def main() -> None:
    args = build_parser().parse_args()
    profile = get_best_config("shu")
    resolved = {
        "epoch": profile.epoch if args.epoch is None else args.epoch,
        "phase_k": profile.phase_k if args.phase_k is None else args.phase_k,
        "beta": profile.beta if args.beta is None else args.beta,
        "patience": profile.patience if args.patience is None else args.patience,
        "batch_size": profile.batch_size if args.batch_size is None else args.batch_size,
        "lr": profile.learning_rate if args.lr is None else args.lr,
        "stage2_epoch": profile.stage2_epoch if args.stage2_epoch is None else args.stage2_epoch,
        "stage2_lr": profile.stage2_lr if args.stage2_lr is None else args.stage2_lr,
        "stage2_stop_rule": profile.stage2_stop_rule if args.stage2_stop_rule is None else args.stage2_stop_rule,
        "split_strategy": profile.split_strategy if args.split_strategy is None else args.split_strategy,
        "standardize": profile.standardize if args.standardize is None else args.standardize,
        "seeds": profile.default_seeds if args.seeds is None else args.seeds,
        "test_sessions": profile.test_sessions if args.test_sessions is None else args.test_sessions,
    }
    print("Resolved SHU readout-ablation configuration:")
    print(json.dumps(resolved, indent=2, ensure_ascii=False))
    if args.dry_run:
        print(f"readouts={','.join(READOUTS)}; subjects={args.subjects}")
        return

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parent = Path(args.result_dir) / f"shu_readout_7-35hz_{timestamp}"
    parent.mkdir(parents=True, exist_ok=True)
    rows_by_readout: dict[str, list[dict]] = {}
    all_rows: list[dict] = []
    output_dirs: dict[str, str] = {}

    for readout in READOUTS:
        print("\n" + "=" * 80)
        print(f"SHU readout={readout}")
        print("=" * 80)
        cli = _make_shu_cli(args, readout, parent / readout)
        rows, _, _, output = shu_cross_session.run_experiment(cli)
        rows_by_readout[readout] = rows
        all_rows.extend(rows)
        output_dirs[readout] = str(output)

    session_rows, subject_rows, comparisons = compute_statistics(rows_by_readout)
    _write_csv(parent / "all_session_metrics.csv", all_rows)
    _write_csv(parent / "subject_session_accuracy.csv", session_rows)
    _write_csv(parent / "subject_level_accuracy.csv", subject_rows)
    _write_csv(parent / "paired_statistics.csv", comparisons)
    payload = {
        "protocol": "SHU Session 1 -> selected Sessions 2--5",
        "alignment_source": "supplied cs.zip training protocol; project 7-35 Hz preprocessing",
        "statistical_unit": "subject",
        "aggregation": "mean over selected target sessions and seeds within subject",
        "readouts": list(READOUTS),
        "resolved_configuration": resolved,
        "output_dirs": output_dirs,
        "subject_level_accuracy": subject_rows,
        "comparisons": comparisons,
    }
    (parent / "paired_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSubject-level paired statistics (phase_membrane - control)")
    for row in comparisons:
        print(
            f"{row['control']:<18} delta={row['mean_difference_percentage_points']:+.3f} pt "
            f"W/T/L={row['wins']}/{row['ties']}/{row['losses']} "
            f"p_holm={row['wilcoxon_p_holm']:.5f} "
            f"r_rb={row['rank_biserial']:.3f} dz={row['cohens_dz']:.3f}"
        )
    print(f"Results saved to: {parent}")


if __name__ == "__main__":
    main()
