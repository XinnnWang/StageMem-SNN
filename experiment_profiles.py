"""Central dataset-specific reference configurations.

The main and ablation entry points import this module so that a single dataset
never silently uses different training budgets. Explicit command-line values
always override the profile.

StageMem uses fixed CV5 profiles, while LOSO and SHU use Stage-1-only
source-validation checkpoints. SHU Session 1 is split 80/20, Stage 2 is off,
and Sessions 2--5 remain untouched label-free alignment/test sessions. All
formal profiles use the fixed seeds 2025/2026/2027.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DatasetBestConfig:
    epoch: int
    phase_k: int
    beta: float
    patience: int = 200
    batch_size: int = 16
    learning_rate: float = 1e-3
    n_splits: int = 5
    val_ratio: float = 0.2
    early_stopping: bool = True
    early_stopping_min_delta: float = 0.0
    stage2_epoch: int = 600
    stage2_lr: float = 1e-4
    stage2_stop_rule: str = "fixed"
    default_seeds: str = "2025"
    split_strategy: str = "stratified"
    standardize: bool = True
    test_sessions: str = "2-5"
    dropout: float = 0.5


DATASET_BEST_CONFIGS: dict[str, DatasetBestConfig] = {
    # StageMem configuration: 22 channels, 4 classes.
    "bciiv2a": DatasetBestConfig(
        epoch=1500,
        phase_k=4,
        beta=2.0,
        stage2_epoch=600,
        stage2_lr=1e-4,
        stage2_stop_rule="fixed",
        default_seeds="2025,2026,2027",
    ),
    # StageMem configuration: 3 channels, 2 classes.
    "bciiv2b": DatasetBestConfig(
        epoch=1000,
        phase_k=8,
        beta=8.0,
        stage2_epoch=600,
        stage2_lr=1e-4,
        stage2_stop_rule="fixed",
        default_seeds="2025,2026,2027",
    ),
    # SHU cross-session configuration with 7--35 Hz preprocessing.
    "shu": DatasetBestConfig(
        epoch=800,
        phase_k=4,
        beta=2.0,
        patience=100,
        batch_size=16,
        learning_rate=1e-3,
        val_ratio=0.2,
        stage2_epoch=0,
        stage2_lr=1e-4,
        stage2_stop_rule="none",
        default_seeds="2025,2026,2027",
        split_strategy="tail",
        standardize=False,
        test_sessions="2-5",
        dropout=0.5,
    ),
}

_ALIASES = {
    "2a": "bciiv2a",
    "bci2a": "bciiv2a",
    "bciiv2a": "bciiv2a",
    "2b": "bciiv2b",
    "bci2b": "bciiv2b",
    "bciiv2b": "bciiv2b",
    "shu": "shu",
}


def normalize_profile_dataset(dataset: str) -> str:
    key = str(dataset).strip().lower()
    if key not in _ALIASES:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected bciiv2a, bciiv2b or shu."
        )
    return _ALIASES[key]


def get_best_config(dataset: str) -> DatasetBestConfig:
    return DATASET_BEST_CONFIGS[normalize_profile_dataset(dataset)]


def best_config_dict(dataset: str) -> dict:
    return asdict(get_best_config(dataset))
