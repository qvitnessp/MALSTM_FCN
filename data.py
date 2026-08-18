from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


ECG_CLASSES = ("normal", "abnormal")


def load_array(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        archive = np.load(path)
        if len(archive.files) != 1:
            raise ValueError(f"{path} contains multiple arrays; use a .npy file instead")
        return archive[archive.files[0]]
    raise ValueError("Data files must use .npy or single-array .npz format")


def normalize_labels(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if y.ndim == 2:
        y = y.argmax(axis=1)
    y = y.reshape(-1)
    classes, encoded = np.unique(y, return_inverse=True)
    return encoded.astype(np.int64), classes


def _read_ecg_lead(path: Path) -> np.ndarray:
    """Read the signal-value column from one ECG lead file."""
    try:
        values = np.loadtxt(path, dtype=np.float32, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read ECG signal {path}: {exc}") from exc
    if values.shape[1] < 2 or values.shape[0] == 0:
        raise ValueError(f"{path} must contain sample-index and signal-value columns")
    return values[:, 1]


def _standardize_signal(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean()
    std = signal.std()
    return ((signal - mean) / max(float(std), 1e-8)).astype(np.float32)


def _pad_signal(signal: np.ndarray, length: int) -> np.ndarray:
    """Right-pad a signal with zeros without changing its original samples."""
    if len(signal) > length:
        raise ValueError(
            f"Cannot pad a signal of length {len(signal)} to the shorter length {length}"
        )
    padded = np.zeros(length, dtype=np.float32)
    padded[: len(signal)] = signal
    return padded


def load_ecg_dataset(
    root: str | Path,
    target_length: int | None = None,
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the Olszewski ECG folders as (samples, leads, timesteps).

    A sample is identified by its common filename stem and consists of lead
    ``.0`` and lead ``.1``.  The original beats have different durations, so
    both leads are right-padded with zeros to ``target_length`` (the longest
    beat when omitted). Labels are 0 for normal and 1 for abnormal.
    """
    root = Path(root)
    records: list[tuple[Path, Path, int]] = []
    lengths: list[int] = []

    for label, class_name in enumerate(ECG_CLASSES):
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing ECG class directory: {class_dir}")
        for lead0 in sorted(class_dir.glob("*.0")):
            lead1 = lead0.with_suffix(".1")
            annotation = lead0.with_suffix(".ann")
            if not lead1.is_file() or not annotation.is_file():
                raise FileNotFoundError(
                    f"Incomplete ECG sample {lead0.stem}: expected .0, .1 and .ann files"
                )
            signal0 = _read_ecg_lead(lead0)
            signal1 = _read_ecg_lead(lead1)
            if len(signal0) != len(signal1):
                raise ValueError(f"Lead lengths differ for ECG sample {lead0.stem}")
            records.append((lead0, lead1, label))
            lengths.append(len(signal0))

    if not records:
        raise ValueError(f"No ECG samples found below {root}")
    if target_length is None:
        target_length = max(lengths)
    if target_length < 2:
        raise ValueError("target_length must be at least 2")

    x = np.empty((len(records), 2, target_length), dtype=np.float32)
    y = np.empty(len(records), dtype=np.int64)
    for index, (lead0, lead1, label) in enumerate(records):
        signal0 = _read_ecg_lead(lead0)
        signal1 = _read_ecg_lead(lead1)
        if standardize:
            # Normalize before padding so padded positions remain exactly zero.
            signal0 = _standardize_signal(signal0)
            signal1 = _standardize_signal(signal1)
        x[index, 0] = _pad_signal(signal0, target_length)
        x[index, 1] = _pad_signal(signal1, target_length)
        y[index] = label

    return x.astype(np.float32), y, np.asarray(ECG_CLASSES)


def stratified_split(
    y: np.ndarray,
    val_ratio: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return train/validation indices while preserving class proportions."""
    y = np.asarray(y).reshape(-1)
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        if len(indices) < 2:
            raise ValueError(f"Class {label!r} needs at least two samples for a split")
        indices = rng.permutation(indices)
        val_count = int(round(len(indices) * val_ratio))
        val_count = min(max(val_count, 1), len(indices) - 1)
        val_parts.append(indices[:val_count])
        train_parts.append(indices[val_count:])
    return rng.permutation(np.concatenate(train_parts)), rng.permutation(
        np.concatenate(val_parts)
    )


def make_loader(
    x: np.ndarray,
    y: np.ndarray | None,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    x_tensor = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if y is None:
        dataset = TensorDataset(x_tensor)
    else:
        dataset = TensorDataset(x_tensor, torch.as_tensor(y, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
