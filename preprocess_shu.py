#!/usr/bin/env python3
"""Preprocess the 25-subject, five-session SHU motor-imagery dataset.

Expected raw filename::

    sub-001_ses-01_task_motorimagery_eeg.mat

The official trial MAT files contain ``data`` (trials, 32 channels, 1000
samples) and ``labels`` (left/right encoded as 1/2). They are already cleaned and baseline-corrected. This project intentionally
applies the same 7--35 Hz band-pass used by the 2a/2b pipelines. The supplied
SHU cross-session code is used to align the train/validation/test protocol, not
to change this project's frequency band.

Output layout::

    data/shu/250Hz_7-35Hz/session_01/data_id1.npy
    data/shu/250Hz_7-35Hz/session_01/label_id1.npy
    ...

The paper protocol is Session 1 training/validation and Sessions 2--5 testing.
No random train/test split is performed during preprocessing.
"""
from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path
import re

import numpy as np
from scipy import io as scio
from scipy import signal


FILE_RE = re.compile(
    r"sub-(?P<subject>\d+)_ses-(?P<session>\d+)_task_motorimagery_eeg\.mat$",
    re.IGNORECASE,
)
DEFAULT_FS = 250
DEFAULT_CHANNELS = 32
DEFAULT_SAMPLES = 1000


def parse_ids(value: str, *, name: str, minimum: int, maximum: int) -> list[int]:
    selected: list[int] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            lo, hi = item.split("-", 1)
            selected.extend(range(int(lo), int(hi) + 1))
        else:
            selected.append(int(item))
    selected = sorted(set(selected))
    if not selected or any(x < minimum or x > maximum for x in selected):
        raise ValueError(f"--{name} must contain IDs in {minimum}..{maximum}.")
    return selected


def parse_band(value: str) -> tuple[float, float] | None:
    text = str(value).strip().lower()
    if text in {"none", "reference", "raw", "source"}:
        return None
    try:
        low, high = (float(x) for x in text.split("-", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("--band must be 'none' or look like 7-35.") from exc
    if not 0 < low < high:
        raise ValueError("--band must satisfy 0 < low < high.")
    return low, high


def _load_hdf5(path: Path) -> dict[str, np.ndarray]:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            f"{path} is MATLAB v7.3/HDF5. Install h5py with: pip install h5py"
        ) from exc
    arrays: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as handle:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind not in {"O", "S", "U"}:
                arrays[name.split("/")[-1].lower()] = np.asarray(obj)
        handle.visititems(visitor)
    return arrays


def load_mat_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Load only explicit data/labels variables; never guess arbitrary arrays."""
    try:
        mat = scio.loadmat(path)
        arrays = {str(k).lower(): np.asarray(v) for k, v in mat.items()
                  if not str(k).startswith("__")}
        backend = "scipy.io.loadmat"
    except (NotImplementedError, ValueError, OSError):
        arrays = _load_hdf5(path)
        backend = "h5py"
    if "data" not in arrays or "labels" not in arrays:
        shapes = {key: list(value.shape) for key, value in arrays.items()}
        raise KeyError(
            f"{path} must contain variables named 'data' and 'labels'; found {shapes}. "
            "This loader targets the 25-subject/five-session SHU 2022 dataset."
        )
    return arrays["data"], arrays["labels"], backend


def orient_trials(data: np.ndarray, n_labels: int) -> np.ndarray:
    data = np.asarray(data).squeeze()
    if data.ndim != 3:
        raise ValueError(f"SHU data must be 3-D, got {data.shape}.")
    candidates = []
    for order in permutations(range(3)):
        shape = tuple(data.shape[i] for i in order)
        if shape[0] == n_labels and shape[1] == DEFAULT_CHANNELS:
            candidates.append((order, shape))
    if len(candidates) != 1:
        raise ValueError(
            f"Cannot uniquely orient data {data.shape} with {n_labels} labels and "
            f"{DEFAULT_CHANNELS} channels; candidates={candidates}."
        )
    order, _ = candidates[0]
    result = np.transpose(data, order).astype(np.float32, copy=False)
    if result.shape[2] != DEFAULT_SAMPLES:
        raise ValueError(
            f"Expected 1000 samples (4 s at 250 Hz), got {result.shape[2]}. "
            "Confirm that these are the SHU trial MAT files."
        )
    return result


def normalize_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).reshape(-1)
    if not np.all(np.isfinite(labels)):
        raise ValueError("Labels contain NaN or infinite values.")
    labels = labels.astype(np.int64)
    unique = set(np.unique(labels).tolist())
    if unique == {1, 2}:
        labels = labels - 1
    elif unique != {0, 1}:
        raise ValueError(f"Expected SHU labels {{1,2}} (or already normalized {{0,1}}), got {sorted(unique)}.")
    return labels


def filter_trials(data: np.ndarray, fs: int, band: tuple[float, float]) -> np.ndarray:
    low, high = band
    if high >= fs / 2:
        raise ValueError(f"Upper band edge {high} must be below Nyquist {fs / 2} Hz.")
    sos = signal.butter(6, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1).astype(np.float32)


def discover_files(path_value: str | Path) -> dict[tuple[int, int], Path]:
    supplied = Path(path_value).expanduser()
    root = supplied.parent if supplied.suffix.lower() == ".mat" else supplied
    if not root.exists():
        raise FileNotFoundError(f"SHU path does not exist: {root}")
    paths = list(root.rglob("*.mat"))
    if supplied.is_file():
        # Keep the explicitly supplied file first for --inspect, while still
        # discovering the remaining subjects/sessions beside it for batch use.
        paths = [supplied] + [path for path in paths if path != supplied]
    found: dict[tuple[int, int], Path] = {}
    for path in paths:
        match = FILE_RE.match(path.name)
        if match:
            key = int(match.group("subject")), int(match.group("session"))
            if key in found:
                raise ValueError(f"Duplicate SHU subject/session {key}: {found[key]} and {path}")
            found[key] = path
    if not found:
        raise FileNotFoundError(
            f"No files matching sub-XXX_ses-YY_task_motorimagery_eeg.mat under {root}."
        )
    return found


def inspect_one(path: Path) -> None:
    raw_data, raw_labels, backend = load_mat_arrays(path)
    labels = normalize_labels(raw_labels)
    data = orient_trials(raw_data, len(labels))
    print(json.dumps({
        "path": str(path), "loader": backend,
        "raw_data_shape": list(raw_data.shape), "raw_label_shape": list(raw_labels.shape),
        "oriented_shape": list(data.shape), "labels": np.unique(labels).tolist(),
    }, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SHU 2022 five-session MI preprocessing (default 7-35 Hz).")
    parser.add_argument("--seed", type=int, default=2025, help="Reproducibility seed; preprocessing itself is deterministic.")
    parser.add_argument(
        "--data_path", required=True,
        help="A SHU MAT file or root folder, e.g. /path/to/SHU/sub-001_ses-01_task_motorimagery_eeg.mat",
    )
    parser.add_argument("--output_dir", default="./data/shu/250Hz_7-35Hz")
    parser.add_argument("--subjects", default="1-25")
    parser.add_argument("--sessions", default="1-5")
    parser.add_argument("--fs", type=int, default=DEFAULT_FS)
    parser.add_argument("--band", default="7-35", help="Project default: 7-35 Hz. Use none only for a separate sensitivity run.")
    parser.add_argument("--inspect", action="store_true", help="Validate and print one MAT file without writing output.")
    parser.add_argument("--allow_missing", action="store_true", help="Process available selected files instead of requiring a complete grid.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    np.random.seed(args.seed)
    files = discover_files(args.data_path)
    if args.inspect:
        inspect_one(next(iter(files.values())))
        return
    subjects = parse_ids(args.subjects, name="subjects", minimum=1, maximum=25)
    sessions = parse_ids(args.sessions, name="sessions", minimum=1, maximum=5)
    band = parse_band(args.band)
    requested = [(subject, session) for subject in subjects for session in sessions]
    missing = [key for key in requested if key not in files]
    if missing and not args.allow_missing:
        preview = ", ".join(f"sub-{s:03d}/ses-{e:02d}" for s, e in missing[:10])
        raise FileNotFoundError(
            f"Missing {len(missing)} selected SHU files ({preview}). "
            "Use --subjects/--sessions to select downloaded data, or --allow_missing for a partial smoke test."
        )

    output = Path(args.output_dir).expanduser()
    records = []
    for subject, session_id in requested:
        path = files.get((subject, session_id))
        if path is None:
            continue
        raw_data, raw_labels, backend = load_mat_arrays(path)
        labels = normalize_labels(raw_labels)
        data = orient_trials(raw_data, len(labels))
        if band is not None:
            data = filter_trials(data, args.fs, band)
        session_dir = output / f"session_{session_id:02d}"
        session_dir.mkdir(parents=True, exist_ok=True)
        np.save(session_dir / f"data_id{subject}.npy", data)
        np.save(session_dir / f"label_id{subject}.npy", labels)
        record = {
            "subject": subject, "session": session_id, "source": str(path),
            "data_shape": list(data.shape), "class_counts": {
                str(label): int(np.sum(labels == label)) for label in np.unique(labels)
            }, "loader": backend,
            "extra_bandpass_hz": list(band) if band is not None else None,
        }
        records.append(record)
        print(f"sub-{subject:03d} ses-{session_id:02d}: {data.shape}, labels={record['class_counts']}")

    metadata = {
        "dataset": "SHU cross-session MI dataset (Ma et al., 2022)",
        "protocol": "session 01 train/validation; sessions 02-05 are separate tests",
        "source_filter_hz": [0.5, 40.0],
        "extra_bandpass_hz": list(band) if band is not None else None,
        "sampling_rate_hz": args.fs,
        "filter_scope": (
            "source-provided filter only" if band is None
            else "project 7-35 Hz band-pass per already-segmented four-second trial"
        ),
        "labels": {"0": "left hand", "1": "right hand"},
        "records": records,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {len(records)} subject-session files to {output}")


if __name__ == "__main__":
    main()
