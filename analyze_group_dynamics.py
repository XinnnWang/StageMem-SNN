#!/usr/bin/env python3
"""Aggregate held-out StageMem dynamics at the subject level.

Input files are produced by ``cv5.py --export_dynamics``.  Every held-out trial
is included; folds and seeds are averaged within subject before uncertainty is
estimated across subjects.  The input-stage quantity is 7--35 Hz within-window
log power and must not be described as baseline-normalised ERD/ERS.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CLASS_NAMES = {
    2: ["Left hand", "Right hand"],
    4: ["Left hand", "Right hand", "Feet", "Tongue"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Subject-level aggregation of held-out StageMem dynamics."
    )
    parser.add_argument(
        "--input_dir", required=True,
        help="CV output directory containing dynamics/*.npz.",
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Default: <input_dir>/group_dynamics.",
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=20250911)
    parser.add_argument(
        "--no_plots", action="store_true",
        help="Write CSV/JSON only; do not require matplotlib.",
    )
    return parser


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: np.ndarray, iterations: int, rng) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        return float(values[0]), float(values[0])
    indices = rng.integers(0, values.size, size=(iterations, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def load_records(input_dir: Path) -> tuple[list[dict], list[str], int]:
    files = sorted((input_dir / "dynamics").glob("*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No dynamics/*.npz files found under {input_dir}. Run cv5.py "
            "with --export_dynamics first."
        )
    records = []
    expected_channels = None
    expected_k = None
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            channels = [str(v) for v in data["channel_names"].tolist()]
            phase_k = int(data["phase_k"])
            if expected_channels is None:
                expected_channels = channels
                expected_k = phase_k
            if channels != expected_channels or phase_k != expected_k:
                raise ValueError(
                    "All dynamics files must use the same channels and phase_k."
                )
            n_trials = len(data["y_true"])
            for index in range(n_trials):
                records.append({
                    "source_file": path.name,
                    "subject": int(data["subject"]),
                    "seed": int(data["seed"]),
                    "fold": int(data["fold"]),
                    "trial_index": int(data["pooled_subject_trial_index"][index]),
                    "class_id": int(data["y_true"][index]),
                    "predicted_class": int(data["y_pred"][index]),
                    "correct": bool(data["correct"][index]),
                    "latent_stage": data["stage_rates"][index].mean(axis=1),
                    "membrane": float(data["membrane_mean"][index].mean()),
                    "sensor_stage": data["input_stage_log_power"][index],
                })
    return records, expected_channels, int(expected_k)


def aggregate_subjects(records: list[dict], n_classes: int, phase_k: int,
                       n_channels: int) -> dict[tuple[int, int], dict]:
    subjects = sorted({r["subject"] for r in records})
    result = {}
    for subject in subjects:
        for class_id in range(n_classes):
            subset = [
                r for r in records
                if r["subject"] == subject and r["class_id"] == class_id
            ]
            if not subset:
                continue
            latent = np.stack([r["latent_stage"] for r in subset])
            sensor = np.stack([r["sensor_stage"] for r in subset])
            if latent.shape[1] != phase_k or sensor.shape[1:] != (phase_k, n_channels):
                raise ValueError("Unexpected dynamics array shape.")
            result[(subject, class_id)] = {
                "n_trial_seed_observations": len(subset),
                "latent_stage": latent.mean(axis=0),
                "membrane": float(np.mean([r["membrane"] for r in subset])),
                "sensor_stage": sensor.mean(axis=0),
                "accuracy": float(np.mean([r["correct"] for r in subset])),
            }
    return result


def main() -> None:
    args = build_parser().parse_args()
    if args.bootstrap < 1:
        raise ValueError("--bootstrap must be >= 1")
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir else input_dir / "group_dynamics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    records, channels, phase_k = load_records(input_dir)
    class_ids = sorted({r["class_id"] for r in records})
    n_classes = max(class_ids) + 1
    class_names = CLASS_NAMES.get(n_classes, [f"Class {i}" for i in range(n_classes)])
    subject_values = aggregate_subjects(
        records, n_classes, phase_k, len(channels)
    )
    subjects = sorted({key[0] for key in subject_values})
    rng = np.random.default_rng(args.bootstrap_seed)

    subject_rows = []
    for (subject, class_id), values in sorted(subject_values.items()):
        row = {
            "subject": subject,
            "class_id": class_id,
            "class_name": class_names[class_id],
            "n_trial_seed_observations": values["n_trial_seed_observations"],
            "class_accuracy": values["accuracy"],
            "membrane_mean_over_hidden_units": values["membrane"],
        }
        for stage in range(phase_k):
            row[f"latent_stage_{stage + 1}_mean_rate"] = values["latent_stage"][stage]
        subject_rows.append(row)
    write_csv(output_dir / "subject_class_dynamics.csv", subject_rows)

    group_rows = []
    for class_id in range(n_classes):
        available = [s for s in subjects if (s, class_id) in subject_values]
        for stage in range(phase_k):
            values = np.asarray([
                subject_values[(s, class_id)]["latent_stage"][stage]
                for s in available
            ])
            low, high = bootstrap_ci(values, args.bootstrap, rng)
            group_rows.append({
                "quantity": "latent_stage_mean_rate",
                "class_id": class_id,
                "class_name": class_names[class_id],
                "stage": stage + 1,
                "channel": "all_hidden_units",
                "n_subjects": len(available),
                "mean": float(values.mean()),
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
            })
        membrane_values = np.asarray([
            subject_values[(s, class_id)]["membrane"] for s in available
        ])
        low, high = bootstrap_ci(membrane_values, args.bootstrap, rng)
        group_rows.append({
            "quantity": "membrane_mean_over_hidden_units",
            "class_id": class_id,
            "class_name": class_names[class_id],
            "stage": "all",
            "channel": "all_hidden_units",
            "n_subjects": len(available),
            "mean": float(membrane_values.mean()),
            "bootstrap_ci95_low": low,
            "bootstrap_ci95_high": high,
        })
        for channel_index, channel in enumerate(channels):
            for stage in range(phase_k):
                values = np.asarray([
                    subject_values[(s, class_id)]["sensor_stage"][stage, channel_index]
                    for s in available
                ])
                low, high = bootstrap_ci(values, args.bootstrap, rng)
                group_rows.append({
                    "quantity": "standardized_input_7_35hz_log_power",
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "stage": stage + 1,
                    "channel": channel,
                    "n_subjects": len(available),
                    "mean": float(values.mean()),
                    "bootstrap_ci95_low": low,
                    "bootstrap_ci95_high": high,
                })
    write_csv(output_dir / "group_class_dynamics.csv", group_rows)

    trial_rows = [{
        "source_file": r["source_file"],
        "subject": r["subject"],
        "seed": r["seed"],
        "fold": r["fold"],
        "pooled_subject_trial_index": r["trial_index"],
        "class_id": r["class_id"],
        "predicted_class": r["predicted_class"],
        "correct": r["correct"],
    } for r in records]
    write_csv(output_dir / "trial_index.csv", trial_rows)

    manifest = {
        "input_dir": str(input_dir),
        "n_dynamics_files": len({r["source_file"] for r in records}),
        "n_trial_seed_observations": len(records),
        "subjects": subjects,
        "classes": class_names,
        "phase_k": phase_k,
        "channels": channels,
        "independent_statistical_unit": "subject",
        "within_subject_aggregation": "all held-out trials, folds and seeds",
        "selection": "all held-out trials; no correctness filtering",
        "uncertainty": f"subject bootstrap 95% CI, {args.bootstrap} resamples",
        "interpretation_warning": (
            "standardized_input_7_35hz_log_power is within-window band-limited "
            "power, not baseline-normalised ERD/ERS"
        ),
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not args.no_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        x = np.arange(1, phase_k + 1)
        for class_id in range(n_classes):
            rows = [
                row for row in group_rows
                if row["quantity"] == "latent_stage_mean_rate"
                and row["class_id"] == class_id
            ]
            mean = np.asarray([row["mean"] for row in rows])
            low = np.asarray([row["bootstrap_ci95_low"] for row in rows])
            high = np.asarray([row["bootstrap_ci95_high"] for row in rows])
            ax.plot(x, mean, marker="o", label=class_names[class_id])
            ax.fill_between(x, low, high, alpha=0.16)
        ax.set_xlabel("Temporal stage")
        ax.set_ylabel("Mean firing rate across hidden units")
        ax.set_xticks(x)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / "class_conditioned_stage_rates.png", dpi=300)
        fig.savefig(output_dir / "class_conditioned_stage_rates.pdf")
        plt.close(fig)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Saved group-level dynamics analysis to: {output_dir}")


if __name__ == "__main__":
    main()
