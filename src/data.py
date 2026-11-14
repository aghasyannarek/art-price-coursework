"""Train-only feature fitting, grouped splits, and identical global batches."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NUMERIC = ("year", "area")
CATEGORICAL = ("artist", "technique", "signature", "condition")
REQUIRED = ("artwork_id", "price", *NUMERIC, *CATEGORICAL)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def number(value):
    if value is None or str(value).strip() == "":
        return float("nan")
    try:
        result = float(value)
    except (ValueError, TypeError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def load_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(REQUIRED).issubset(reader.fieldnames or []):
            raise ValueError(f"CSV needs columns: {REQUIRED}")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty dataset")
    for i, row in enumerate(rows, start=2):
        price = number(row["price"])
        if not row["artwork_id"].strip() or not math.isfinite(price) or price <= 0:
            raise ValueError(f"Row {i}: artwork_id and finite positive price required")
    return rows


def grouped_split(rows, seed=42):
    groups = sorted({r["artwork_id"] for r in rows})
    if len(groups) < 10:
        raise ValueError("At least 10 distinct artwork groups required")
    np.random.default_rng(seed).shuffle(groups)
    a, b = int(len(groups) * 0.7), int(len(groups) * 0.85)
    group_sets = (set(groups[:a]), set(groups[a:b]), set(groups[b:]))
    return {name: [i for i, r in enumerate(rows) if r["artwork_id"] in group]
            for name, group in zip(("train", "validation", "test"), group_sets)}


def artist_reference_values(rows, reference, exclude_artwork=False):
    """Exclude the full artwork group when encoding training examples."""
    group_totals = defaultdict(lambda: [0.0, 0])
    artist_groups = defaultdict(lambda: [0.0, 0])
    if exclude_artwork:
        for row in rows:
            artist = row["artist"].strip().casefold()
            for totals in (group_totals[row["artwork_id"]], artist_groups[(artist, row["artwork_id"])]):
                totals[0] += float(row["price"])
                totals[1] += 1
    values = []
    for row in rows:
        artist = row["artist"].strip().casefold()
        price_sum, count = reference["artists"].get(artist, [0.0, 0])
        total_sum, total_count = reference["total"]
        if exclude_artwork:
            excluded_sum, excluded_count = artist_groups[(artist, row["artwork_id"])]
            price_sum -= excluded_sum
            count -= excluded_count
            group_sum, group_count = group_totals[row["artwork_id"]]
            total_sum -= group_sum
            total_count -= group_count
        if total_count <= 0:
            raise ValueError("Artist reference requires at least two training artwork groups")
        prior = total_sum / total_count
        average = (price_sum + reference["strength"] * prior) / (count + reference["strength"])
        values.append([math.log1p(average), math.log1p(count)])
    return np.array(values, dtype=np.float64)


def fit_features(train_rows, max_categories=128, artist_prior=None):
    if max_categories < 1:
        raise ValueError("max_categories must be positive")
    columns = np.array([[number(r[c]) for c in NUMERIC] for r in train_rows], dtype=np.float64)
    median = [float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else 0.0
              for col in columns.T]
    columns = np.where(np.isfinite(columns), columns, median)
    mean, scale = columns.mean(axis=0), columns.std(axis=0)
    scale[scale == 0] = 1.0
    vocab = {}
    for c in CATEGORICAL:
        counts = Counter(r[c].strip().casefold() for r in train_rows)
        vocab[c] = sorted(counts, key=lambda v: (-counts[v], v))[:max_categories]
    features = {"median": median, "mean": mean.tolist(), "scale": scale.tolist(), "vocabulary": vocab}
    if artist_prior is not None:
        if not math.isfinite(artist_prior) or artist_prior <= 0:
            raise ValueError("Artist prior strength must be finite and positive")
        artists = defaultdict(lambda: [0.0, 0])
        for row in train_rows:
            totals = artists[row["artist"].strip().casefold()]
            totals[0] += float(row["price"])
            totals[1] += 1
        reference = {"strength": artist_prior, "artists": dict(artists),
                     "total": [sum(v[0] for v in artists.values()), len(train_rows)]}
        values = artist_reference_values(train_rows, reference, exclude_artwork=True)
        reference_scale = values.std(axis=0)
        reference_scale[reference_scale == 0] = 1
        reference.update({"mean": values.mean(axis=0).tolist(), "scale": reference_scale.tolist()})
        features["artist_reference"] = reference
    return features


def transform(rows, features, exclude_artwork=False):
    nums = np.array([[number(r[c]) for c in NUMERIC] for r in rows], dtype=np.float64)
    missing = ~np.isfinite(nums)
    nums = (np.where(missing, features["median"], nums) - features["mean"]) / features["scale"]
    blocks = [nums, missing.astype(float)]
    for c in CATEGORICAL:
        vocab = {v: i + 1 for i, v in enumerate(features["vocabulary"][c])}
        block = np.zeros((len(rows), len(vocab) + 1), dtype=np.float32)
        block[np.arange(len(rows)), [vocab.get(r[c].strip().casefold(), 0) for r in rows]] = 1
        blocks.append(block)
    if "artist_reference" in features:
        reference = features["artist_reference"]
        values = artist_reference_values(rows, reference, exclude_artwork)
        blocks.append((values - reference["mean"]) / reference["scale"])
    return np.concatenate(blocks, axis=1).astype(np.float32)


def prepare(csv_path, output, currency, seed=42, kind="real", max_categories=128, artist_prior=None):
    if kind not in ("real", "synthetic"):
        raise ValueError("Unknown dataset kind")
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty; preserve existing dataset versions")
    rows = load_rows(csv_path)
    splits = grouped_split(rows, seed)
    features = fit_features([rows[i] for i in splits["train"]], max_categories=max_categories, artist_prior=artist_prior)
    out.mkdir(parents=True, exist_ok=True)
    json_write(out / "features.json", features)
    json_write(out / "splits.json", {k: [rows[i]["artwork_id"] for i in v] for k, v in splits.items()})
    for name, indices in splits.items():
        part = [rows[i] for i in indices]
        np.savez_compressed(out / f"{name}.npz", x=transform(part, features, exclude_artwork=name == "train"),
                            y=np.array([float(r["price"]) for r in part], dtype=np.float64))
    manifest = {"schema_version": 1, "dataset_kind": kind, "currency": currency,
                "source_sha256": digest(csv_path), "split_seed": seed, "max_categories": max_categories,
                "artist_prior": artist_prior,
                "rows": len(rows), "groups": len({r["artwork_id"] for r in rows}),
                "counts": {k: len(v) for k, v in splits.items()},
                "files": {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()}}
    json_write(out / "manifest.json", manifest)
    return manifest


def global_batches(size, batch_size, world_size, rank, seed):
    """Drop the same last global batch for every topology; never pad examples."""
    if batch_size <= 0 or world_size <= 0 or batch_size % world_size or not 0 <= rank < world_size:
        raise ValueError("Positive global batch must divide evenly across processes")
    if size < batch_size:
        raise ValueError("Training set smaller than global batch")
    order = np.random.default_rng(seed).permutation(size)
    local = batch_size // world_size
    for start in range(0, size - batch_size + 1, batch_size):
        yield order[start + rank * local:start + (rank + 1) * local]
