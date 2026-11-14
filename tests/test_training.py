"""Runtime checks used in CI with CPU PyTorch installed."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import prepare

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed in this environment")
class TrainingTests(unittest.TestCase):
    def test_price_transforms_round_trip_and_reject_unknown_values(self):
        import torch
        from src.train import price_from_output, training_target
        prices = torch.tensor([0, 1, 90, 1815, 35000], dtype=torch.float64)
        for transform_name in ("log1p", "sqrt"):
            with self.subTest(target_transform=transform_name):
                decoded = price_from_output(training_target(prices, transform_name), transform_name)
                torch.testing.assert_close(decoded, prices, rtol=1e-6, atol=1e-5)
                self.assertEqual(price_from_output(torch.tensor([-1.0]), transform_name).item(), 0)
        with self.assertRaises(ValueError):
            price_from_output(prices, "unknown")
        with self.assertRaises(ValueError):
            training_target(prices, "unknown")

    def test_single_and_two_process_training_and_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fixture.csv"
            subprocess.run([sys.executable, "tools/demo_data.py", "--output", str(source)], cwd=ROOT, check=True)
            prepared = root / "prepared"
            prepare(source, prepared, "DEMO", kind="synthetic")
            common = ["--data", str(prepared), "--epochs", "2", "--width", "8", "--threads", "1",
                      "--global-batch", "128", "--evaluate-test", "--no-mlflow"]
            single, ddp = root / "single", root / "ddp"
            subprocess.run([sys.executable, "-m", "src.train", *common, "--output", str(single)], cwd=ROOT, check=True, timeout=120)
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                            "-m", "src.train", *common, "--output", str(ddp)], cwd=ROOT, check=True, timeout=120,
                           env={**os.environ, "OMP_NUM_THREADS": "1"})
            one, two = [json.loads((p / "run.json").read_text()) for p in (single, ddp)]
            self.assertEqual(one["world_size"], 1)
            self.assertEqual(two["world_size"], 2)
            self.assertEqual(two["node_count"], 1)  # local processes do not prove Azure multi-node
            self.assertEqual(one["metrics"]["test_count"], two["metrics"]["test_count"])
            self.assertEqual(two["metrics"]["test_count"], json.loads((prepared / "manifest.json").read_text())["counts"]["test"])
            self.assertEqual(one["samples_per_epoch"], two["samples_per_epoch"])
            c1 = torch.load(single / "model.pt", weights_only=True)
            c2 = torch.load(ddp / "model.pt", weights_only=True)
            for key, value in c1["state_dict"].items():
                np.testing.assert_allclose(value.numpy(), c2["state_dict"][key].numpy(), rtol=1e-4, atol=1e-6)
            subprocess.run([sys.executable, "-m", "src.predict", "--model-dir", str(single), "--input", str(source),
                            "--output", str(root / "predictions.csv")], cwd=ROOT, check=True, timeout=30)
            sqrt_run = root / "sqrt"
            subprocess.run([sys.executable, "-m", "src.train", *common, "--target-transform", "sqrt",
                            "--output", str(sqrt_run)], cwd=ROOT, check=True, timeout=120)
            sqrt_checkpoint = torch.load(sqrt_run / "model.pt", weights_only=True)
            self.assertEqual(sqrt_checkpoint["target_transform"], "sqrt")
            subprocess.run([sys.executable, "-m", "src.predict", "--model-dir", str(sqrt_run),
                            "--input", str(source), "--output", str(root / "sqrt-predictions.csv")],
                           cwd=ROOT, check=True, timeout=30)
            import csv
            from src.data import transform
            from src.train import model_for
            with source.open() as f:
                rows = list(csv.DictReader(f))
            model = model_for(sqrt_checkpoint["input_features"], sqrt_checkpoint["width"])
            model.load_state_dict(sqrt_checkpoint["state_dict"])
            features = json.loads((sqrt_run / "features.json").read_text())
            with torch.no_grad():
                expected = model(torch.from_numpy(transform(rows, features))).squeeze(1).double().clamp_min(0).square() * 100
            with (root / "sqrt-predictions.csv").open() as f:
                actual = [float(row["predicted_price"]) for row in csv.DictReader(f)]
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
