#!/usr/bin/env python3
"""Formal StageMem-SNN ablations requested for the paper.

Suites
------
neuron   : LIF vs PLIF vs ALIF (same encoder/readout/training budget)
stage_k  : StageMem K in {2, 4, 8}
membrane     : mean vs last-step vs temporal-max membrane aggregation
normalization: train-fold-only standardization on vs off
all          : deduplicated union of all suites

Each configuration is evaluated by the existing subject-wise CV runner.  The
script additionally writes subject-level Friedman and paired Wilcoxon tests with
Holm correction; folds/seeds are first averaged within subject, so the formal
statistical unit remains the participant.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

import cv5
from experiment_profiles import get_best_config


@dataclass(frozen=True)
class Config:
    name: str
    neuron: str
    readout: str
    phase_k: int
    standardize: bool = True


def _dataset_list(value: str) -> list[str]:
    value = str(value).lower().strip()
    if value == "all":
        return ["bciiv2a", "bciiv2b"]
    values = [v.strip() for v in value.split(",") if v.strip()]
    invalid = [v for v in values if v not in ("bciiv2a", "bciiv2b")]
    if invalid:
        raise ValueError(f"Unsupported dataset(s): {invalid}")
    return list(dict.fromkeys(values))


def _suite_configs(suite: str, default_k: int) -> dict[str, list[Config]]:
    ref = Config(f"alif_k{default_k}_mem_mean", "alif", "phase_membrane_mean", default_k)
    suites = {
        "neuron": [
            Config(f"lif_k{default_k}_mem_mean", "lif", "phase_membrane_mean", default_k),
            Config(f"plif_k{default_k}_mem_mean", "plif", "phase_membrane_mean", default_k),
            ref,
        ],
        "stage_k": [
            Config("alif_k2_mem_mean", "alif", "phase_membrane_mean", 2),
            Config("alif_k4_mem_mean", "alif", "phase_membrane_mean", 4),
            Config("alif_k8_mem_mean", "alif", "phase_membrane_mean", 8),
        ],
        "membrane": [
            ref,
            Config(f"alif_k{default_k}_mem_last", "alif", "phase_membrane_last", default_k),
            Config(f"alif_k{default_k}_mem_max", "alif", "phase_membrane_max", default_k),
        ],
        "normalization": [
            ref,
            Config(f"alif_k{default_k}_mem_mean_no_standardize", "alif",
                   "phase_membrane_mean", default_k, False),
        ],
    }
    if suite == "all":
        return suites
    if suite not in suites:
        raise ValueError(f"Unknown suite: {suite}")
    return {suite: suites[suite]}


def _deduplicate(groups: dict[str, list[Config]]) -> list[Config]:
    seen: dict[tuple[str, str, int, bool], Config] = {}
    for configs in groups.values():
        for cfg in configs:
            seen.setdefault((cfg.neuron, cfg.readout, cfg.phase_k, cfg.standardize), cfg)
    return list(seen.values())


def _build_args(base: argparse.Namespace, dataset: str, cfg: Config,
                parent: Path) -> argparse.Namespace:
    profile = get_best_config(dataset)
    ns = cv5.build_arg_parser().parse_args([])
    overrides = {
        "dataset": dataset,
        "model": "stagemem",
        "subjects": base.subjects,
        "seeds": base.seeds,
        "device": base.device,
        "data_dir": base.data_dir,
        "result_dir": str(parent),
        "tag": cfg.name,
        "neuron": cfg.neuron,
        "readout": cfg.readout,
        "phase_k": cfg.phase_k,
        "alif_backend": base.alif_backend,
        "epoch": base.epoch if base.epoch is not None else profile.epoch,
        "patience": base.patience if base.patience is not None else profile.patience,
        "batch_size": base.batch_size if base.batch_size is not None else profile.batch_size,
        "stage2_epoch": base.stage2_epoch if base.stage2_epoch is not None else profile.stage2_epoch,
        "stage2_lr": base.stage2_lr if base.stage2_lr is not None else profile.stage2_lr,
        "stage2_stop_rule": base.stage2_stop_rule if base.stage2_stop_rule is not None else profile.stage2_stop_rule,
        "beta": profile.beta,
        "csp_init": True,
        "benchmark_warmup": base.benchmark_warmup,
        "benchmark_repeats": base.benchmark_repeats,
        "standardize": cfg.standardize,
    }
    if base.quick:
        overrides.update({
            "subjects": "1,2", "seeds": "2025", "n_splits": 2,
            "epoch": 3, "patience": 2, "stage2_epoch": 0,
            "benchmark_warmup": 0, "benchmark_repeats": 1,
        })
    for key, value in overrides.items():
        setattr(ns, key, value)
    cv5.finalize_args(ns)
    cv5.setup_device(ns)
    return ns


def _subject_accuracy(summary: dict) -> dict[str, float]:
    return {
        str(subject): float(metrics["accuracy"])
        for subject, metrics in summary.get("by_subject", {}).items()
    }


def _holm(p_values: Iterable[float]) -> list[float]:
    p = np.asarray(list(p_values), dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted.tolist()


def _rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    d = x - y
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d), method="average")
    pos = float(ranks[d > 0].sum())
    neg = float(ranks[d < 0].sum())
    return (pos - neg) / max(pos + neg, 1.0)


def _statistics(group_name: str, configs: list[Config], results: dict[str, dict],
                reference: str) -> dict:
    labels = [c.name for c in configs]
    common = sorted(set.intersection(*[
        set(results[label]["subject_accuracy"]) for label in labels
    ]), key=int)
    arrays = {
        label: np.asarray([results[label]["subject_accuracy"][s] for s in common], dtype=float)
        for label in labels
    }
    out = {"suite": group_name, "subjects": common, "reference": reference, "friedman": None,
           "paired": []}
    if len(labels) >= 3 and len(common) >= 2:
        stat, p = friedmanchisquare(*[arrays[label] for label in labels])
        out["friedman"] = {"chi2": float(stat), "p": float(p), "k": len(labels), "n": len(common)}
    raw = []
    temp = []
    for label in labels:
        if label == reference:
            continue
        x, y = arrays[reference], arrays[label]
        try:
            w = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
            p = float(w.pvalue)
            statistic = float(w.statistic)
        except ValueError:
            p, statistic = 1.0, 0.0
        raw.append(p)
        temp.append({
            "reference": reference,
            "comparison": label,
            "n": int(len(common)),
            "mean_difference": float(np.mean(x - y)),
            "wins": int(np.sum(x > y)),
            "ties": int(np.sum(x == y)),
            "losses": int(np.sum(x < y)),
            "wilcoxon_W": statistic,
            "p_raw": p,
            "rank_biserial": float(_rank_biserial(x, y)),
        })
    for row, p_adj in zip(temp, _holm(raw)):
        row["p_holm"] = float(p_adj)
    out["paired"] = temp
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="LIF/PLIF/ALIF, Stage K and membrane-pooling ablations.")
    parser.add_argument("--dataset", default="all", help="all, bciiv2a, bciiv2b, or comma-separated")
    parser.add_argument("--suite", choices=["neuron", "stage_k", "membrane", "normalization", "all"], default="all")
    parser.add_argument("--subjects", default="1-9")
    parser.add_argument("--seeds", "--seed", dest="seeds", default="2025")
    parser.add_argument("--device", default="0")
    parser.add_argument("--alif_backend", choices=["cupy", "torch"], default="cupy")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--result_dir", default="./results_extended_ablation")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--stage2_epoch", type=int, default=None)
    parser.add_argument("--stage2_lr", type=float, default=None)
    parser.add_argument("--stage2_stop_rule", choices=["baseline", "fixed"], default=None)
    parser.add_argument("--benchmark_warmup", type=int, default=5)
    parser.add_argument("--benchmark_repeats", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="Two-subject, two-fold, three-epoch smoke run")
    args = parser.parse_args()

    root = Path(args.result_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    for dataset in _dataset_list(args.dataset):
        profile = get_best_config(dataset)
        groups = _suite_configs(args.suite, profile.phase_k)
        configs = _deduplicate(groups)
        parent = root / f"{dataset}_{args.suite}_{timestamp}"
        parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dataset": dataset, "suite": args.suite,
            "configs": [asdict(c) for c in configs],
            "groups": {k: [c.name for c in v] for k, v in groups.items()},
            "statistical_unit": "subject (folds and seeds averaged within subject)",
        }
        (parent / "experiment_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        results: dict[str, dict] = {}
        summary_rows = []
        for cfg in configs:
            print(f"\n{'=' * 88}\n{dataset} | {cfg.name}\n{'=' * 88}")
            ns = _build_args(args, dataset, cfg, parent)
            rows, details, summary, out_dir = cv5.run_cv(ns)
            subject_acc = _subject_accuracy(summary)
            results[cfg.name] = {
                "config": asdict(cfg), "subject_accuracy": subject_acc,
                "summary": summary, "out_dir": str(out_dir),
            }
            summary_rows.append({
                "dataset": dataset, "config": cfg.name, "neuron": cfg.neuron,
                "readout": cfg.readout, "phase_k": cfg.phase_k,
                "standardize": cfg.standardize,
                "accuracy_mean": summary["accuracy"]["mean"],
                "accuracy_std": summary["accuracy"]["std"],
                "balanced_accuracy_mean": summary["balanced_accuracy"]["mean"],
                "kappa_mean": summary["kappa"]["mean"],
                "f1_macro_mean": summary["f1_macro"]["mean"],
                "firing_rate_mean": summary.get("firing_rate", {}).get("mean", float("nan")),
                "params": summary.get("params", 0),
                "model_size_kb": summary["model_size_kb"]["mean"],
                "macs": summary["macs"]["mean"],
                "effective_acs": summary["effective_acs"]["mean"],
                "energy_45nm_uJ": summary["energy_45nm_uJ"]["mean"],
                "latency_batch1_ms": summary["latency_batch1_ms"]["mean"],
                "throughput_samples_s": summary["throughput_samples_s"]["mean"],
                "out_dir": str(out_dir),
            })
            _write_csv(parent / "ablation_summary.csv", summary_rows)
            (parent / "ablation_results.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

        stats = []
        for suite_name, suite_cfgs in groups.items():
            reference = {
                "neuron": f"alif_k{profile.phase_k}_mem_mean",
                "stage_k": f"alif_k{profile.phase_k}_mem_mean",
                "membrane": f"alif_k{profile.phase_k}_mem_mean",
                "normalization": f"alif_k{profile.phase_k}_mem_mean",
            }[suite_name]
            stats.append(_statistics(suite_name, suite_cfgs, results, reference))
        (parent / "paired_statistics.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        flat = []
        for block in stats:
            for row in block["paired"]:
                flat.append({"suite": block["suite"], **row})
        _write_csv(parent / "paired_statistics.csv", flat)
        print(f"\nSaved extended ablation artefacts: {parent}")


if __name__ == "__main__":
    main()
