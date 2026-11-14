"""Reproduce dataset integrity checks and retain their inputs and summaries."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data import digest, fit_features, json_write


def check(prepared, normalized, workbook):
    root = Path(prepared)
    manifest = json.loads((root / "manifest.json").read_text())
    groups = json.loads((root / "splits.json").read_text())
    sets = {k: set(v) for k, v in groups.items()}
    if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
        raise ValueError("Artwork groups overlap between splits")
    with open(normalized, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len({r["lot_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate auction lot IDs")
    image_splits = defaultdict(set)
    row_splits = {g: s for s, ids in sets.items() for g in ids}
    for row in rows:
        if row["image_id"]:
            image_splits[row["image_id"]].add(row_splits[row["artwork_id"]])
    if not all(len(s) == 1 for s in image_splits.values()):
        raise ValueError("Shared image IDs overlap between splits")
    if digest(normalized) != manifest["source_sha256"]:
        raise ValueError("Normalized CSV differs from prepared manifest")
    train_rows = [r for r in rows if r["artwork_id"] in sets["train"]]
    fitted = json.loads((root / "features.json").read_text())
    if fitted != fit_features(train_rows, max_categories=manifest.get("max_categories", 128),
                              artist_prior=manifest.get("artist_prior")):
        raise ValueError("Feature encoder does not match training rows only")
    prices = np.array([float(r["price"]) for r in rows])
    areas = np.array([float(r["area"]) for r in rows if r["area"]])
    summary = {"prepared_path": str(prepared), "normalized_path": str(normalized),
               "normalized_source_sha256": digest(normalized), "workbook_sha256": digest(workbook),
               "split_rows": manifest["counts"], "split_groups": {k: len(v) for k, v in sets.items()},
               "price_quantiles_eur": dict(zip(["min", "p25", "median", "p75", "p95", "p99", "max"],
                                                np.quantile(prices, [0, .25, .5, .75, .95, .99, 1]).tolist())),
               "area_quantiles_cm2_proxy": dict(zip(["min", "median", "p99", "max"], np.quantile(areas, [0, .5, .99, 1]).tolist())),
               "retained_auction_date_min": min(r["auction_date"] for r in rows if r["auction_date"]),
               "retained_auction_date_max": max(r["auction_date"] for r in rows if r["auction_date"]),
               "checks": {"distinct_lot_ids": len(rows), "artwork_groups_disjoint": True,
                          "shared_image_ids_disjoint": True, "prepared_checksums_match": True,
                          "features_fitted_on_train_only": True}}
    metadata_path = Path(workbook).parent / "repod-metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        record = next(f["dataFile"] for f in metadata["data"]["files"] if f["dataFile"]["filename"] == Path(workbook).name)
        md5 = hashlib.md5()
        with open(workbook, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                md5.update(chunk)
        if md5.hexdigest() != record["md5"]:
            raise ValueError("Workbook differs from repository MD5")
        summary["repository_md5"] = md5.hexdigest()
        summary["checks"]["repository_md5_matches"] = True
    for filename, expected in manifest["files"].items():
        if digest(root / filename) != expected:
            raise ValueError(f"Prepared checksum mismatch: {filename}")
    for name in ("train", "validation", "test"):
        with np.load(root / f"{name}.npz", allow_pickle=False) as archive:
            if not np.isfinite(archive["x"]).all() or not np.isfinite(archive["y"]).all():
                raise ValueError(f"Nonfinite prepared values: {name}")
            if archive["x"].shape[0] != manifest["counts"][name]:
                raise ValueError(f"Split count mismatch: {name}")
            summary["input_features"] = archive["x"].shape[1]
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepared", default="data/prepared/artworks-v2")
    p.add_argument("--normalized", default="data/raw/artworks-v2.csv")
    p.add_argument("--workbook", default="data/raw/results_2024_05_11.xlsx")
    p.add_argument("--output", default="reports/preparation-checks.json")
    a = p.parse_args()
    result = check(a.prepared, a.normalized, a.workbook)
    json_write(a.output, result)
    print(json.dumps(result, indent=2))
