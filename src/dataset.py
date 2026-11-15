import json
from pathlib import Path

import numpy as np
import torch

from src.data import digest

TensorSplit = tuple[torch.Tensor, torch.Tensor]


def load_manifest(data_directory: Path) -> dict:
    """Verify every recorded file, including test data even when it is not used."""
    manifest_path = data_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_files = {
        "features.json", "splits.json", "train.npz", "validation.npz", "test.npz"
    }
    missing_files = required_files - manifest.get("files", {}).keys()
    if missing_files:
        raise ValueError(f"Dataset manifest is missing checksums: {sorted(missing_files)}")
    for field in ("dataset_kind", "currency"):
        if field not in manifest:
            raise ValueError(f"Dataset manifest is missing {field!r}: {manifest_path}")
    for filename, expected_checksum in manifest["files"].items():
        if digest(data_directory / filename) != expected_checksum:
            raise ValueError(f"Dataset checksum failed: {filename}")
    return manifest


def load_split(data_directory: Path, split_name: str, manifest: dict) -> TensorSplit:
    """Read arrays as saved, rejecting malformed data before DDP model setup."""
    split_path = data_directory / f"{split_name}.npz"
    with np.load(split_path, allow_pickle=False) as archive:
        if not {"x", "y"}.issubset(archive.files):
            raise ValueError(f"Prepared split needs x and y arrays: {split_path}")
        features, prices = archive["x"], archive["y"]

    if features.ndim != 2 or prices.ndim != 1 or len(features) != len(prices):
        raise ValueError(f"Expected matching x[N, features] and y[N] arrays: {split_path}")
    if len(prices) == 0 or features.shape[1] == 0:
        raise ValueError(f"Prepared split has no samples or features: {split_path}")
    if features.dtype != np.float32 or not np.issubdtype(prices.dtype, np.floating):
        raise ValueError(f"Expected float32 features and floating-point prices: {split_path}")
    if not np.isfinite(features).all() or not np.isfinite(prices).all():
        raise ValueError(f"Prepared split contains non-finite values: {split_path}")
    if (prices < 0).any():
        raise ValueError(f"Prepared split contains negative prices: {split_path}")
    expected_count = manifest.get("counts", {}).get(split_name)
    if expected_count is not None and len(prices) != expected_count:
        raise ValueError(f"Prepared split count differs from manifest: {split_path}")
    return torch.from_numpy(features), torch.from_numpy(prices)


def load_training_data(
    data_directory: Path, manifest: dict, evaluate_test: bool
) -> dict[str, TensorSplit]:
    """Load the fixed train/validation splits and optionally the held-out test set."""
    split_names = ("train", "validation", "test") if evaluate_test else ("train", "validation")
    splits = {
        name: load_split(data_directory, name, manifest)
        for name in split_names
    }
    input_features = splits["train"][0].shape[1]
    for name, (features, _) in splits.items():
        if features.shape[1] != input_features:
            raise ValueError(f"Feature count in {name} differs from the training split")
    return splits
