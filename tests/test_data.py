import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import REQUIRED, artist_reference_values, fit_features, global_batches, grouped_split, load_rows, prepare, transform
from tools.normalize_repod import numeric


def fixture():
    return [dict(zip(REQUIRED, [f"work-{i // 2}", 100 + i, 1950 + i, 400 + i,
                                f"artist-{i % 5}", "etching", "signed", "good"])) for i in range(80)]


class DataTests(unittest.TestCase):
    def test_grouped_split_is_disjoint_and_reproducible(self):
        rows = fixture()
        splits = grouped_split(rows)
        groups = [{rows[i]["artwork_id"] for i in ids} for ids in splits.values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(sorted(i for ids in splits.values() for i in ids), list(range(len(rows))))
        self.assertEqual(splits, grouped_split(rows))

    def test_unseen_categories_do_not_modify_fitted_features(self):
        rows = fixture()
        fitted = fit_features(rows[:40])
        before = json.dumps(fitted, sort_keys=True)
        unknown = {**rows[0], "artist": "UNSEEN", "year": "", "area": "not a number"}
        x = transform([unknown], fitted)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[0, 4], 1)  # unknown artist bucket after numeric + missing flags
        self.assertEqual(before, json.dumps(fitted, sort_keys=True))

    def test_global_batch_has_same_examples_and_step_count(self):
        baseline = list(global_batches(103, 16, 1, 0, 42))
        distributed = [list(global_batches(103, 16, 2, rank, 42)) for rank in range(2)]
        self.assertEqual(len(baseline), 6)
        for step, ids in enumerate(baseline):
            np.testing.assert_array_equal(ids, np.concatenate([distributed[0][step], distributed[1][step]]))
        self.assertEqual(len(set(np.concatenate(baseline).tolist())), 96)

    def test_nondivisible_global_batch_rejected(self):
        with self.assertRaises(ValueError):
            list(global_batches(100, 15, 2, 0, 42))

    def test_prepare_creates_versioned_manifest_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "fixture.csv"
            with source.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=REQUIRED)
                w.writeheader()
                w.writerows(fixture())
            output = Path(tmp) / "v1"
            manifest = prepare(source, output, "DEMO", kind="synthetic")
            self.assertEqual(sum(manifest["counts"].values()), 80)
            self.assertEqual(len(manifest["files"]), 5)
            self.assertEqual(manifest["dataset_kind"], "synthetic")
            with self.assertRaises(ValueError):
                prepare(source, output, "DEMO")
            with np.load(output / "test.npz", allow_pickle=False) as z:
                self.assertEqual(len(z["y"]), manifest["counts"]["test"])

    def test_invalid_price_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.csv"
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=REQUIRED)
                w.writeheader()
                w.writerow({**fixture()[0], "price": "nan"})
            with self.assertRaises(ValueError):
                load_rows(path)

    def test_larger_vocabulary_preserves_categories_and_split(self):
        rows = fixture()
        small = fit_features(rows, max_categories=2)
        large = fit_features(rows, max_categories=5)
        self.assertEqual(len(small["vocabulary"]["artist"]), 2)
        self.assertEqual(len(large["vocabulary"]["artist"]), 5)
        self.assertEqual(transform(rows, large).shape[1], transform(rows, small).shape[1] + 3)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "fixture.csv"
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=REQUIRED)
                writer.writeheader()
                writer.writerows(rows)
            prepare(source, Path(tmp) / "small", "DEMO", kind="synthetic", max_categories=2)
            manifest = prepare(source, Path(tmp) / "large", "DEMO", kind="synthetic", max_categories=5)
            self.assertEqual(manifest["max_categories"], 5)
            self.assertEqual((Path(tmp) / "small/splits.json").read_bytes(),
                             (Path(tmp) / "large/splits.json").read_bytes())

    def test_artist_reference_excludes_whole_artwork_and_ignores_prediction_targets(self):
        rows = fixture()
        features = fit_features(rows, artist_prior=5)
        reference = artist_reference_values(rows, features["artist_reference"], exclude_artwork=True)
        altered = [{**row, "price": "100000"} if row["artwork_id"] == rows[0]["artwork_id"] else row for row in rows]
        altered_features = fit_features(altered, artist_prior=5)
        altered_reference = artist_reference_values(altered, altered_features["artist_reference"], exclude_artwork=True)
        np.testing.assert_allclose(reference[:2], altered_reference[:2], rtol=1e-12)
        np.testing.assert_array_equal(transform(rows[:2], features), transform(altered[:2], features))
        unknown = {**rows[0], "artist": "UNSEEN", "price": ""}
        values = artist_reference_values([unknown], features["artist_reference"])
        self.assertEqual(values[0, 1], 0)
        self.assertTrue(np.isfinite(transform([unknown], features)).all())

    def test_ambiguous_money_is_rejected(self):
        for value in ["1,200", "1.200,00", "1200 PLN", True, float("inf")]:
            with self.assertRaises(ValueError):
                numeric(value)
        self.assertEqual(numeric(1200), 1200)


if __name__ == "__main__":
    unittest.main()
