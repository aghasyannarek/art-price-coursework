"""Load a trusted saved checkpoint and its train-fitted feature encoder."""
import argparse
import csv
import json
from pathlib import Path

import torch

from src.data import NUMERIC, CATEGORICAL, transform
from src.train import model_for, price_from_output

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--input", required=True, help="CSV with numeric/categorical feature columns; price not needed")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(a.model_dir)
    checkpoint = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
    features = json.loads((root / "features.json").read_text())
    with open(a.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set((*NUMERIC, *CATEGORICAL)).issubset(reader.fieldnames or []):
            raise ValueError("Input CSV missing feature columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV is empty")
    model = model_for(checkpoint["input_features"], checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        output = model(torch.from_numpy(transform(rows, features))).squeeze(1)
        prediction = price_from_output(output, checkpoint.get("target_transform", "log1p"))
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Non-finite prediction")
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["artwork_id", "predicted_price"])
        writer.writerows((r.get("artwork_id", i), v) for i, (r, v) in enumerate(zip(rows, prediction.tolist())))
