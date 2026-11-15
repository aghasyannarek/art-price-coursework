import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import CATEGORICAL, NUMERIC, transform
from src.model import model_for, price_from_output


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the existing model-directory, input-CSV, and output-CSV arguments."""
    argument_parser = argparse.ArgumentParser(
        description="Predict artwork prices using a trained model."
    )
    argument_parser.add_argument(
        "--model-dir", required=True, help="Directory with model.pt and features.json."
    )
    argument_parser.add_argument(
        "--input", required=True, help="CSV containing artwork features; price is not required."
    )
    argument_parser.add_argument(
        "--output", required=True, help="Path where predictions will be saved."
    )
    return argument_parser.parse_args(argv)


def validate_feature_configuration(features: dict, input_features: int) -> None:
    try:
        for name in ("median", "mean", "scale"):
            values = np.asarray(features[name], dtype=np.float64)
            if values.shape != (len(NUMERIC),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid numeric feature configuration: {name}")
        if (np.asarray(features["scale"]) <= 0).any():
            raise ValueError("Numeric feature scales must be positive")
        encoded_columns = len(NUMERIC) * 2
        for name in CATEGORICAL:
            vocabulary = features["vocabulary"][name]
            if not isinstance(vocabulary, list) or any(
                not isinstance(value, str) for value in vocabulary
            ):
                raise ValueError(f"Invalid categorical feature configuration: {name}")
            if len(set(vocabulary)) != len(vocabulary):
                raise ValueError(f"Duplicate categories in saved vocabulary: {name}")
            encoded_columns += len(vocabulary) + 1
        if "artist_reference" in features:
            encoded_columns += 2
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete saved feature configuration: {error}") from error
    if encoded_columns != input_features:
        raise ValueError(
            f"Saved features produce {encoded_columns} columns, "
            f"but the model expects {input_features}"
        )


def load_model(model_directory: Path) -> tuple[nn.Module, dict, dict]:
    """Load CPU weights and the train-fitted encoder, including legacy checkpoints."""
    model_directory = Path(model_directory)
    checkpoint_path = model_directory / "model.pt"
    features_path = model_directory / "features.json"

    for path in (checkpoint_path, features_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required model artifact does not exist: {path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required_keys = {"state_dict", "input_features", "width"}
    if not isinstance(checkpoint, dict) or not required_keys.issubset(checkpoint):
        raise ValueError(f"Checkpoint must contain {sorted(required_keys)}: {checkpoint_path}")
    target_transform = checkpoint.get("target_transform", "log1p")
    if target_transform not in ("log1p", "sqrt"):
        raise ValueError(f"Unknown target transform: {target_transform}")
    features = json.loads(features_path.read_text(encoding="utf-8"))
    validate_feature_configuration(features, checkpoint["input_features"])
    model = model_for(checkpoint["input_features"], checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint, features


def load_input_data(input_path: Path) -> list[dict[str, str]]:
    """Require all feature columns and rows; empty numeric cells remain imputable."""
    with Path(input_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required_columns = set(NUMERIC + CATEGORICAL)
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV is empty.")
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(row[column] is None for column in required_columns):
            raise ValueError(f"Input CSV row {row_number} does not match its header")
    return rows


def predict_prices(
    model: nn.Module, checkpoint: dict, rows: list[dict], features: dict
) -> list[float]:
    """Use the saved feature rules and recover finite, nonnegative prices."""
    transformed_data = transform(rows, features)
    if transformed_data.shape[1] != checkpoint["input_features"]:
        raise ValueError("Transformed feature count differs from the checkpoint")
    if not np.isfinite(transformed_data).all():
        raise ValueError("Saved feature configuration produced non-finite input values")
    with torch.no_grad():
        model_output = model(torch.from_numpy(transformed_data)).squeeze(1)
        predictions = price_from_output(
            model_output, checkpoint.get("target_transform", "log1p")
        )
    if not torch.isfinite(predictions).all() or (predictions < 0).any():
        raise RuntimeError("Model produced non-finite or negative predictions.")
    return predictions.tolist()


def save_predictions(rows: list[dict], predictions: list[float], output_path: Path) -> None:
    """Write the existing artwork_id,predicted_price CSV format in input order."""
    if len(rows) != len(predictions):
        raise ValueError("Each input row must have exactly one prediction")
    if any(not math.isfinite(value) or value < 0 for value in predictions):
        raise ValueError("Predicted prices must be finite and nonnegative")
    with Path(output_path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["artwork_id", "predicted_price"])
        for index, (row, prediction) in enumerate(zip(rows, predictions)):
            artwork_id = row.get("artwork_id") or index
            writer.writerow([artwork_id, prediction])


def main(argv: list[str] | None = None) -> None:
    """Coordinate checkpoint loading, input validation, inference, and CSV output."""
    arguments = parse_arguments(argv)
    model, checkpoint, features = load_model(Path(arguments.model_dir))
    artwork_rows = load_input_data(Path(arguments.input))
    predictions = predict_prices(model, checkpoint, artwork_rows, features)
    save_predictions(artwork_rows, predictions, Path(arguments.output))
    print(f"Successfully predicted {len(predictions)} artwork prices.")
    print(f"Results saved to: {arguments.output}")


if __name__ == "__main__":
    main()
