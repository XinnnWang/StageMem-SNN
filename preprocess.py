"""Preprocessing entry for StageMem motor-imagery experiments.

Supported datasets
------------------
1. bciiv2a / BNCI2014001 / BCI Competition IV Dataset 2a
   Raw files: A01T.gdf ... A09T.gdf, A01E.gdf ... A09E.gdf,
   labels:    A01E.mat ... A09E.mat with key ``classlabel``.

2. bciiv2b / BNCI2014004 / BCI Competition IV Dataset 2b
   Raw files are expected in the common Graz naming form, e.g.
   B0101T.gdf, B0102T.gdf, B0103T.gdf, B0104E.gdf, B0105E.gdf.
   Evaluation labels are expected as matching .mat files with key
   ``classlabel``. Training sessions default to 01T-03T and evaluation
   sessions default to 04E-05E.

The unified project preprocessing protocol is:
continuous-record detrending -> band-pass filtering -> optional resampling ->
4-second trial segmentation -> class-wise 5/6:1/6 train/validation split.
BCI-IV-2b support is an extension added for local baseline development.
All datasets use the same 7--35 Hz passband by default.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import re
import warnings

import mne
import numpy as np
from scipy import signal
import scipy.io as scio


BCI2A_22_CHANNELS = [
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

BCI2B_3_CHANNELS = ["C3", "Cz", "C4"]

DATASET_ALIASES = {
    "0": "bciiv2a",
    "2a": "bciiv2a",
    "bci2a": "bciiv2a",
    "bciiv2a": "bciiv2a",
    "bnci2014001": "bciiv2a",
    "1": "bciiv2b",
    "2b": "bciiv2b",
    "bci2b": "bciiv2b",
    "bciiv2b": "bciiv2b",
    "bnci2014004": "bciiv2b",
}

BCI2A_CHANNEL_PRESETS = {
    "2": ["C3", "C4"],
    "2e": ["C3", "C4"],
    "2ch": ["C3", "C4"],
    "4": ["C3", "Cz", "C4", "CPz"],
    "4e": ["C3", "Cz", "C4", "CPz"],
    "4ch": ["C3", "Cz", "C4", "CPz"],
    "8": ["FC3", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"],
    "8e": ["FC3", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"],
    "8ch": ["FC3", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"],
    "all": BCI2A_22_CHANNELS,
    "22": BCI2A_22_CHANNELS,
    "22e": BCI2A_22_CHANNELS,
    "22ch": BCI2A_22_CHANNELS,
}

BCI2B_CHANNEL_PRESETS = {
    "2": ["C3", "C4"],
    "2e": ["C3", "C4"],
    "2ch": ["C3", "C4"],
    "3": BCI2B_3_CHANNELS,
    "3e": BCI2B_3_CHANNELS,
    "3ch": BCI2B_3_CHANNELS,
    "all": BCI2B_3_CHANNELS,
}

DATASET_META = {
    "bciiv2a": {
        "n_classes": 4,
        "max_subject": 9,
        "default_channels": "all",
        "channel_presets": BCI2A_CHANNEL_PRESETS,
        "base_channels": BCI2A_22_CHANNELS,
        "label_codes": {"769": 0, "770": 1, "771": 2, "772": 3},
        "unknown_code": "783",
        "default_output": "./data/bciiv2a/250Hz_7-35Hz_preprocess_eeg/",
    },
    "bciiv2b": {
        "n_classes": 2,
        "max_subject": 9,
        "default_channels": "all",
        "channel_presets": BCI2B_CHANNEL_PRESETS,
        "base_channels": BCI2B_3_CHANNELS,
        "label_codes": {"769": 0, "770": 1},
        "unknown_code": "783",
        "default_output": "./data/bciiv2b/250Hz_7-35Hz_preprocess_eeg/",
    },
}


def normalize_dataset(value: str | int | None) -> str:
    key = "bciiv2a" if value is None else str(value).strip().lower()
    if key not in DATASET_ALIASES:
        raise ValueError(f"Unknown dataset {value!r}; use bciiv2a or bciiv2b.")
    return DATASET_ALIASES[key]


def dataset_num_classes(dataset: str | int | None) -> int:
    return int(DATASET_META[normalize_dataset(dataset)]["n_classes"])


def dataset_max_subject(dataset: str | int | None) -> int:
    return int(DATASET_META[normalize_dataset(dataset)]["max_subject"])


def normalize_channels(value: str | None, dataset: str | int | None = "bciiv2a") -> str:
    dataset = normalize_dataset(dataset)
    key = DATASET_META[dataset]["default_channels"] if value is None else str(value).strip().lower()
    presets = DATASET_META[dataset]["channel_presets"]
    if key in ("all", "22", "22e", "22ch") and dataset == "bciiv2a":
        return "all"
    if key in ("all", "3", "3e", "3ch") and dataset == "bciiv2b":
        return "all"
    if key in ("2", "2e", "2ch"):
        return "2"
    if dataset == "bciiv2a" and key in ("4", "4e", "4ch"):
        return "4"
    if dataset == "bciiv2a" and key in ("8", "8e", "8ch"):
        return "8"
    if key in presets:
        # Fallback for explicit preset names.
        return key
    allowed = ", ".join(sorted(set(presets)))
    raise ValueError(f"Unknown --channels {value!r} for {dataset}; allowed presets: {allowed}.")


def channel_names(value: str | None, dataset: str | int | None = "bciiv2a") -> list[str]:
    dataset = normalize_dataset(dataset)
    setting = normalize_channels(value, dataset)
    return list(DATASET_META[dataset]["channel_presets"][setting])


def channel_indices(value: str | None, dataset: str | int | None = "bciiv2a") -> list[int]:
    dataset = normalize_dataset(dataset)
    base = DATASET_META[dataset]["base_channels"]
    return [base.index(name) for name in channel_names(value, dataset)]


def parse_subjects(value: str, dataset: str | int | None = "bciiv2a") -> list[int]:
    max_subject = dataset_max_subject(dataset)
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
    if not selected or any(number < 1 or number > max_subject for number in selected):
        raise ValueError(f"--subjects must contain subject IDs from 1 to {max_subject} for {normalize_dataset(dataset)}.")
    return selected


def parse_sessions(value: str) -> list[int]:
    sessions = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            first, last = token.split("-", 1)
            sessions.extend(range(int(first), int(last) + 1))
        else:
            sessions.append(int(token))
    sessions = sorted(set(sessions))
    if not sessions:
        raise ValueError("Session list must not be empty.")
    return sessions


def raw_data_dir(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    return path.parent if path.suffix.lower() in {".gdf", ".mat"} else path


def _is_placeholder_path(path_value: str | Path) -> bool:
    text = str(path_value).strip().lower().replace("/", "\\")
    return (
        "\\path\\to" in text
        or text in {"path", "\\path", "/path"}
        or "your_path" in text
        or "xxx" in text
    )


def _short_dir_listing(root: Path, limit: int = 20) -> str:
    if not root.exists():
        return "目录不存在"
    files = []
    try:
        for p in root.iterdir():
            files.append(p.name + ("/" if p.is_dir() else ""))
            if len(files) >= limit:
                break
    except Exception as exc:
        return f"无法读取目录：{exc}"
    return ", ".join(files) if files else "目录为空"


def _validate_raw_root(path_value: str | Path, dataset: str) -> Path:
    root = raw_data_dir(path_value)
    if _is_placeholder_path(path_value):
        raise FileNotFoundError(
            "\n[数据路径错误]\n"
            "你现在使用的是示例占位路径：/path/to/BCI_IV_2a_raw。\n"
            "请把它替换成你电脑上的真实数据目录，例如：\n"
            "  python preprocess.py --dataset bciiv2a --data_path /path/to/BCICIV_2a --subjects 1-9 --channels all\n"
            "或者：\n"
            "  python preprocess.py --dataset bciiv2a --data_path ./raw/bciiv2a --subjects 1-9 --channels all\n"
            "\nBCI-IV-2a 目录中至少应能找到 A01T.gdf、A01E.gdf、A01E.mat 等文件。\n"
            "BCI-IV-2b 目录中至少应能找到 B0101T.gdf、B0104E.gdf 等文件。\n"
        )
    if not root.exists():
        raise FileNotFoundError(
            f"\n[数据路径错误]\n原始数据目录不存在：{root}\n"
            "请检查 --data_path 是否写成了真实路径。例如：\n"
            "  ls /path/to/BCICIV_2a/A01T.gdf\n"
            "确认文件存在后再运行 preprocess.py。\n"
        )
    if not root.is_dir():
        raise NotADirectoryError(f"--data_path 应该指向数据目录，而不是普通文件：{root}")
    return root


def _find_raw_file(root: Path, *filenames: str) -> Path:
    """Find a raw file directly under root or recursively under subfolders.

    The recursive search is intentional: many users keep BCI files in subfolders
    such as raw/2a/ or subject01/. File names are matched case-insensitively.
    """
    root = Path(root)
    wanted = [name for name in filenames if name]
    for name in wanted:
        direct = root / name
        if direct.exists():
            return direct

    wanted_lower = {name.lower(): name for name in wanted}
    for p in root.rglob("*"):
        if p.is_file() and p.name.lower() in wanted_lower:
            print(f"  [提示] 在子目录中找到文件：{p}")
            return p

    raise FileNotFoundError(
        "\n[缺少原始数据文件]\n"
        f"数据目录：{root}\n"
        f"需要文件：{', '.join(wanted)}\n"
        f"当前目录内容示例：{_short_dir_listing(root)}\n\n"
        "请确认：\n"
        "1. 你已经下载并解压 BCI Competition IV 数据集；\n"
        "2. BCI-IV-2a 文件名应类似 A01T.gdf、A01E.gdf、A01E.mat；\n"
        "3. BCI-IV-2b 文件名应类似 B0101T.gdf、B0104E.gdf；\n"
        "4. --data_path 指向的是这些文件所在的上级目录。\n"
    )


def output_dir(base_output: str | Path, channels: str | None, dataset: str | int | None = "bciiv2a") -> Path:
    dataset = normalize_dataset(dataset)
    base = Path(base_output).expanduser()
    setting = normalize_channels(channels, dataset)
    if setting == "all":
        return base
    name = base.name.rstrip("/\\")
    return base.parent / f"{name}_{setting}ch"


def preprocessing(data: np.ndarray, fs: int, band: tuple[float, float] = (7, 35)) -> np.ndarray:
    """Detrend and band-pass filter a continuous EEG recording [C, T]."""
    f_low, f_high = band
    if f_high >= fs / 2:
        raise ValueError(f"Band upper edge {f_high} Hz must be below Nyquist {fs / 2} Hz.")
    filtered = signal.detrend(data, axis=-1, type="linear")
    b, a = signal.butter(6, [2.0 * f_low / fs, 2.0 * f_high / fs], "bandpass")
    return signal.filtfilt(b, a, filtered, axis=1)


def _labels_from_mat(truth_path: Path, n_classes: int) -> np.ndarray:
    mat = scio.loadmat(str(truth_path))
    if "classlabel" in mat:
        labels = np.asarray(mat["classlabel"]).reshape(-1).astype(np.int64)
    else:
        accepted = ("true_y", "truey", "label", "labels", "y")
        labels = None
        for key in accepted:
            if key in mat:
                labels = np.asarray(mat[key]).reshape(-1).astype(np.int64)
                print(
                    f"Warning: {truth_path.name} has no official 'classlabel' key; "
                    f"using compatible key '{key}'."
                )
                break
        if labels is None:
            available = [key for key in mat if not key.startswith("__")]
            raise KeyError(
                f"{truth_path} does not contain 'classlabel' or a supported compatible key; keys={available}."
            )
    # Official .mat labels are usually 1-based. Convert to 0-based when needed.
    if labels.size and labels.min() >= 1:
        labels = labels - 1
    if not set(np.unique(labels).tolist()).issubset(set(range(n_classes))):
        raise ValueError(f"Labels in {truth_path} are not compatible with {n_classes} classes: {np.unique(labels)}")
    return labels


def _clean_name(name: str) -> str:
    # MNE/GDF names can look like 'EEG:C3', 'EEG C3', or just 'C3'.
    name = str(name).lower()
    name = name.replace("eeg", "").replace(":", "").replace(".", "")
    name = re.sub(r"[^a-z0-9]", "", name)
    return name


def _event_code(description: str) -> str:
    match = re.search(r"(\d{3,4})", str(description))
    return match.group(1) if match else str(description).strip()


def _read_raw_gdf(path: Path):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Channel names are not unique.*",
            category=RuntimeWarning,
        )
        raw = mne.io.read_raw_gdf(str(path), preload=True, verbose="ERROR")
    return raw


def _continuous_eeg_array(raw, dataset: str, channels: str) -> np.ndarray:
    df = raw.to_data_frame().drop(["time"], axis=1)
    # Remove EOG-like columns first. This is safer for BCI-IV-2b, whose EOG names
    # are not identical across converted distributions.
    eeg_cols = [c for c in df.columns if "eog" not in str(c).lower()]
    df = df[eeg_cols]

    selected = channel_names(channels, dataset)
    if dataset == "bciiv2a":
        data = df.T.to_numpy()
        if data.shape[0] < 22:
            raise ValueError(f"Expected at least 22 EEG channels for BCI-IV-2a, got {data.shape[0]}.")
        return data[channel_indices(channels, dataset), :]

    # bciiv2b: prefer explicit channel-name matching; fallback to first three EEG channels.
    cleaned_to_col = {_clean_name(c): c for c in df.columns}
    chosen_cols = []
    for name in selected:
        key = _clean_name(name)
        if key in cleaned_to_col:
            chosen_cols.append(cleaned_to_col[key])
        else:
            # Accept suffix matches such as 'eegc3'.
            matches = [col for col in df.columns if _clean_name(col).endswith(key)]
            if matches:
                chosen_cols.append(matches[0])
    if len(chosen_cols) != len(selected):
        if len(df.columns) < 3:
            raise ValueError(f"Could not identify C3/Cz/C4 in {list(df.columns)}.")
        fallback = list(df.columns[:3])
        name_to_idx = {"c3": 0, "cz": 1, "c4": 2}
        chosen_cols = [fallback[name_to_idx[_clean_name(name)]] for name in selected]
        print(f"Warning: using first three non-EOG columns as C3/Cz/C4: {fallback}")
    return df[chosen_cols].T.to_numpy()


def _segment_known_trials(pre_data, fs, event_position, event_type, label_codes, trial_seconds=4.0):
    by_label: dict[int, list[np.ndarray]] = {lab: [] for lab in sorted(label_codes.values())}
    length = int(fs * trial_seconds)
    for idx, desc in enumerate(event_type):
        code = _event_code(desc)
        if code in label_codes:
            start = int(float(event_position[idx]) * fs)
            trial = pre_data[:, start:start + length]
            if trial.shape[-1] == length:
                by_label[label_codes[code]].append(trial)
    return by_label


def _split_train_validate_by_class(by_label: dict[int, list[np.ndarray]], ratio=5 / 6):
    train_data, train_label, validate_data, validate_label = [], [], [], []
    for label in sorted(by_label):
        trials = by_label[label]
        n_train = int(len(trials) * ratio)
        train_data.extend(trials[:n_train])
        train_label.extend([label] * n_train)
        validate_data.extend(trials[n_train:])
        validate_label.extend([label] * (len(trials) - n_train))
    return (
        np.asarray(train_data),
        np.asarray(train_label, dtype=np.int64),
        np.asarray(validate_data),
        np.asarray(validate_label, dtype=np.int64),
    )


def _segment_unknown_trials(pre_data, fs, event_position, event_type, unknown_code="783", trial_seconds=4.0):
    trials = []
    length = int(fs * trial_seconds)
    for idx, desc in enumerate(event_type):
        if _event_code(desc) == unknown_code:
            start = int(float(event_position[idx]) * fs)
            trial = pre_data[:, start:start + length]
            if trial.shape[-1] == length:
                trials.append(trial)
    return np.asarray(trials)


def _load_and_filter_gdf(path: Path, dataset: str, channels: str, resample_fs: int, band: tuple[float, float]):
    raw = _read_raw_gdf(path)
    fs = int(raw.info["sfreq"])
    event_position = raw.annotations.onset
    event_type = raw.annotations.description
    eeg = _continuous_eeg_array(raw, dataset, channels)
    pre_data = preprocessing(eeg, fs, band=band)
    if resample_fs != fs:
        pre_data = signal.resample(pre_data, int(pre_data.shape[1] / (fs / resample_fs)), axis=1)
        fs = resample_fs
    return pre_data, fs, event_position, event_type


def get_source_eeg_BNCI2014001(
    person_id: int,
    current_working_dir: str | Path,
    train: bool,
    resample_fs: int = 250,
    channels: str = "all",
    band: tuple[float, float] = (7, 35),
):
    dataset = "bciiv2a"
    root = _validate_raw_root(current_working_dir, dataset)
    if train:
        path = _find_raw_file(root, f"A{person_id:02d}T.gdf")
    else:
        path = _find_raw_file(root, f"A{person_id:02d}E.gdf")
        truth_path = _find_raw_file(root, f"A{person_id:02d}E.mat")

    pre_data, fs, event_position, event_type = _load_and_filter_gdf(path, dataset, channels, resample_fs, band)
    meta = DATASET_META[dataset]
    if train:
        by_label = _segment_known_trials(pre_data, fs, event_position, event_type, meta["label_codes"])
        return _split_train_validate_by_class(by_label)

    test_data = _segment_unknown_trials(pre_data, fs, event_position, event_type, meta["unknown_code"])
    test_label = _labels_from_mat(truth_path, meta["n_classes"])
    if test_data.shape[0] != test_label.shape[0]:
        raise ValueError(
            f"A{person_id:02d}: extracted {test_data.shape[0]} evaluation trials but found {test_label.shape[0]} labels."
        )
    return test_data, test_label


def _bci2b_file(root: Path, person_id: int, session: int, kind: str) -> Path:
    root = _validate_raw_root(root, "bciiv2b")
    candidates = [
        f"B{person_id:02d}{session:02d}{kind}.gdf",
        f"B{person_id}{session:02d}{kind}.gdf",
        f"B{person_id:02d}{session}{kind}.gdf",
    ]
    return _find_raw_file(root, *candidates)


def _bci2b_mat(root: Path, person_id: int, session: int, kind: str) -> Path:
    gdf_path = _bci2b_file(root, person_id, session, kind)
    mat_name = gdf_path.with_suffix(".mat").name
    return _find_raw_file(root, mat_name)


def get_source_eeg_BNCI2014004(
    person_id: int,
    current_working_dir: str | Path,
    resample_fs: int = 250,
    channels: str = "all",
    train_sessions: list[int] | None = None,
    test_sessions: list[int] | None = None,
    band: tuple[float, float] = (7, 35),
):
    """Load BCI-IV-2b as a two-class within-subject dataset.

    This function concatenates training sessions before applying the official
    class-wise 5/6:1/6 train/validation split. Evaluation sessions are
    concatenated as the test set.
    """
    dataset = "bciiv2b"
    root = raw_data_dir(current_working_dir)
    train_sessions = [1, 2, 3] if train_sessions is None else train_sessions
    test_sessions = [4, 5] if test_sessions is None else test_sessions
    meta = DATASET_META[dataset]

    by_label: dict[int, list[np.ndarray]] = {lab: [] for lab in sorted(meta["label_codes"].values())}
    for session in train_sessions:
        path = _bci2b_file(root, person_id, session, "T")
        pre_data, fs, event_position, event_type = _load_and_filter_gdf(path, dataset, channels, resample_fs, band)
        session_trials = _segment_known_trials(pre_data, fs, event_position, event_type, meta["label_codes"])
        for lab, trials in session_trials.items():
            by_label[lab].extend(trials)
    train_data, train_label, validate_data, validate_label = _split_train_validate_by_class(by_label)

    test_data_list, test_label_list = [], []
    for session in test_sessions:
        path = _bci2b_file(root, person_id, session, "E")
        truth_path = _bci2b_mat(root, person_id, session, "E")
        pre_data, fs, event_position, event_type = _load_and_filter_gdf(path, dataset, channels, resample_fs, band)
        trials = _segment_unknown_trials(pre_data, fs, event_position, event_type, meta["unknown_code"])
        labels = _labels_from_mat(truth_path, meta["n_classes"])
        if trials.shape[0] != labels.shape[0]:
            raise ValueError(
                f"B{person_id:02d} session {session:02d}E: extracted {trials.shape[0]} trials but found {labels.shape[0]} labels."
            )
        test_data_list.append(trials)
        test_label_list.append(labels)
    test_data = np.concatenate(test_data_list, axis=0)
    test_label = np.concatenate(test_label_list, axis=0)
    return train_data, train_label, validate_data, validate_label, test_data, test_label


def get_source_dataset(
    dataset: str,
    person_id: int,
    current_working_dir: str | Path,
    resample_fs: int = 250,
    channels: str = "all",
    train_sessions: list[int] | None = None,
    test_sessions: list[int] | None = None,
    band: tuple[float, float] = (7, 35),
):
    dataset = normalize_dataset(dataset)
    if dataset == "bciiv2a":
        train_data, train_label, validate_data, validate_label = get_source_eeg_BNCI2014001(
            person_id, current_working_dir, True, resample_fs, channels, band
        )
        test_data, test_label = get_source_eeg_BNCI2014001(
            person_id, current_working_dir, False, resample_fs, channels, band
        )
        return train_data, train_label, validate_data, validate_label, test_data, test_label
    if dataset == "bciiv2b":
        return get_source_eeg_BNCI2014004(
            person_id, current_working_dir, resample_fs, channels, train_sessions, test_sessions, band
        )
    raise AssertionError(dataset)


def save_data_label(
    work_path: str | Path,
    person_id: int,
    train_data,
    train_label,
    validate_data,
    validate_label,
    test_data,
    test_label,
):
    work_path = Path(work_path)
    for split in ("train", "validate", "test"):
        (work_path / split).mkdir(parents=True, exist_ok=True)
        (work_path / split / "EA").mkdir(parents=True, exist_ok=True)
    np.save(work_path / "train" / f"data_id{person_id}.npy", train_data)
    np.save(work_path / "train" / f"label_id{person_id}.npy", train_label)
    np.save(work_path / "validate" / f"data_id{person_id}.npy", validate_data)
    np.save(work_path / "validate" / f"label_id{person_id}.npy", validate_label)
    np.save(work_path / "test" / f"data_id{person_id}.npy", test_data)
    np.save(work_path / "test" / f"label_id{person_id}.npy", test_label)


def main():
    parser = argparse.ArgumentParser(description="Preprocess BCI-IV-2a/2b for StageMem.")
    parser.add_argument("--seed", type=int, default=2025, help="Reproducibility seed; preprocessing itself is deterministic.")
    parser.add_argument("--dataset", type=str, default="bciiv2a", help="bciiv2a or bciiv2b")
    parser.add_argument("--data_path", type=str, required=True, help="Raw data directory containing the dataset GDF/MAT files.")
    parser.add_argument("--output_dir", type=str, default=None, help="Processed-array output directory.")
    parser.add_argument("--subjects", type=str, default="1-9")
    parser.add_argument("--channels", type=str, default="all")
    parser.add_argument("--resample_fs", type=int, default=250)
    parser.add_argument("--band", type=str, default="7-35", help="Band-pass range as low-high; paper protocol default: 7-35.")
    parser.add_argument("--train_sessions", type=str, default="1,2,3", help="BCI-IV-2b only; default 01T-03T.")
    parser.add_argument("--test_sessions", type=str, default="4,5", help="BCI-IV-2b only; default 04E-05E.")
    args = parser.parse_args()
    np.random.seed(args.seed)

    dataset = normalize_dataset(args.dataset)
    channels = normalize_channels(args.channels, dataset)
    selected_subjects = parse_subjects(args.subjects, dataset)
    raw_root = _validate_raw_root(args.data_path, dataset)
    output_base = args.output_dir or DATASET_META[dataset]["default_output"]
    target_dir = output_dir(output_base, channels, dataset)
    target_dir.mkdir(parents=True, exist_ok=True)
    band = tuple(float(x) for x in args.band.split("-", 1))
    if len(band) != 2:
        raise ValueError("--band must be formatted as low-high, e.g. 7-35")

    train_sessions = parse_sessions(args.train_sessions)
    test_sessions = parse_sessions(args.test_sessions)
    print(f"Dataset      : {dataset}")
    print(f"Raw data dir : {raw_root}")
    print(f"Output dir   : {target_dir}")
    print(f"Subjects     : {selected_subjects}")
    print(f"Channels     : {channels} -> {channel_names(channels, dataset)}")
    print(f"Band         : {band[0]}-{band[1]} Hz")
    if dataset == "bciiv2b":
        print(f"2b sessions  : train={train_sessions}, test={test_sessions}")
    print("Preprocessing: continuous-record filtering before trial segmentation")

    for person_id in selected_subjects:
        print(f"\nPreprocessing subject {person_id:02d}")
        arrays = get_source_dataset(
            dataset=dataset,
            person_id=person_id,
            current_working_dir=args.data_path,
            resample_fs=args.resample_fs,
            channels=channels,
            train_sessions=train_sessions,
            test_sessions=test_sessions,
            band=band,
        )
        train_data, train_label, validate_data, validate_label, test_data, test_label = arrays
        save_data_label(target_dir, person_id, train_data, train_label, validate_data, validate_label, test_data, test_label)
        print(f"  train={train_data.shape}, validate={validate_data.shape}, test={test_data.shape}")
    print(f"\nSaved preprocessed arrays to: {target_dir}")


if __name__ == "__main__":
    main()
