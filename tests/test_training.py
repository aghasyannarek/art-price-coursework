"""End-to-end CPU checks, with real two-worker DDP when sockets are allowed."""

import csv
import importlib.util
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import prepare

ROOT = Path(__file__).resolve().parents[1]
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def local_distributed_support():
    """Explain why a real Gloo test cannot run instead of timing out at rendezvous."""
    if not TORCH_AVAILABLE:
        return False, "PyTorch is not installed"
    import torch.distributed as distributed

    if not distributed.is_available() or not distributed.is_gloo_available():
        return False, "Gloo is not available"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
    except OSError as error:
        return False, f"Local DDP sockets are unavailable: {error}"
    return True, ""


DDP_AVAILABLE, DDP_SKIP_REASON = local_distributed_support()


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this environment")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary_directory.cleanup)
        cls.root = Path(cls.temporary_directory.name)
        cls.source = cls.root / "fixture.csv"
        subprocess.run(
            [sys.executable, "tools/demo_data.py", "--output", str(cls.source)],
            cwd=ROOT, check=True, capture_output=True, timeout=30,
        )
        cls.prepared = cls.root / "prepared"
        prepare(cls.source, cls.prepared, "DEMO", kind="synthetic", artist_prior=5)

    def train_fixture(self, target_transform="log1p", distributed=False):
        output = self.root / f"{target_transform}-{'ddp' if distributed else 'single'}"
        if (output / "model.pt").exists():
            return output
        command = [sys.executable, "-m", "src.train"]
        if distributed:
            command = [
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node=2", "-m", "src.train",
            ]
        command += [
            "--data", str(self.prepared), "--output", str(output), "--epochs", "2",
            "--width", "8", "--threads", "1", "--global-batch", "128",
            "--target-transform", target_transform, "--evaluate-test", "--no-mlflow",
        ]
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=120,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MASTER_ADDR": "127.0.0.1"},
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        return output

    def test_price_transforms_round_trip_and_reject_unknown_values(self):
        import torch
        from src.train import price_from_output, training_target

        prices = torch.tensor([0, 1, 90, 1815, 35000], dtype=torch.float64)
        for transform_name in ("log1p", "sqrt"):
            with self.subTest(target_transform=transform_name):
                targets = training_target(prices, transform_name)
                decoded = price_from_output(targets, transform_name)
                self.assertEqual(targets.dtype, torch.float32)
                self.assertEqual(decoded.dtype, torch.float64)
                torch.testing.assert_close(decoded, prices, rtol=1e-6, atol=1e-5)
                self.assertEqual(price_from_output(torch.tensor([-1.0]), transform_name).item(), 0)
        with self.assertRaises(ValueError):
            price_from_output(prices, "unknown")
        with self.assertRaises(ValueError):
            training_target(prices, "unknown")

    def test_single_process_training_checkpoint_artifacts_and_prediction_csv(self):
        import torch
        from src.data import transform
        from src.predict import load_model
        from src.model import price_from_output

        for target_transform in ("log1p", "sqrt"):
            with self.subTest(target_transform=target_transform):
                output = self.train_fixture(target_transform)
                expected_files = {
                    "model.pt", "run.json", "history.json", "features.json",
                    "manifest.json", "pip-freeze.txt",
                }
                self.assertEqual({path.name for path in output.iterdir()}, expected_files)
                metadata = json.loads((output / "run.json").read_text())
                history = json.loads((output / "history.json").read_text())
                manifest = json.loads((self.prepared / "manifest.json").read_text())
                self.assertEqual(metadata["world_size"], 1)
                self.assertEqual(metadata["metrics"]["test_count"], manifest["counts"]["test"])
                best_record = min(history, key=lambda record: record["validation_rmse"])
                self.assertEqual(metadata["metrics"]["best_epoch"], best_record["epoch"])
                self.assertEqual(
                    metadata["metrics"]["validation_rmse"], best_record["validation_rmse"]
                )
                self.assertEqual(
                    metadata["samples_per_epoch"], manifest["counts"]["train"] // 128 * 128
                )
                self.assertGreater(metadata["ranks"][0]["peak_process_rss_mb"], 0)
                for name in ("features.json", "manifest.json"):
                    self.assertEqual(
                        (output / name).read_bytes(), (self.prepared / name).read_bytes()
                    )
                prediction_path = self.root / f"{target_transform}-predictions.csv"
                completed = subprocess.run([
                    sys.executable, "-m", "src.predict", "--model-dir", str(output),
                    "--input", str(self.source), "--output", str(prediction_path),
                ], cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                with self.source.open() as stream:
                    rows = list(csv.DictReader(stream))
                with prediction_path.open() as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames, ["artwork_id", "predicted_price"])
                    saved = list(reader)
                self.assertEqual(
                    [row["artwork_id"] for row in saved],
                    [row["artwork_id"] for row in rows],
                )
                actual = [float(row["predicted_price"]) for row in saved]
                self.assertTrue(all(math.isfinite(value) and value >= 0 for value in actual))
                model, checkpoint, features = load_model(output)
                self.assertEqual(checkpoint["target_transform"], target_transform)
                with torch.no_grad():
                    expected = price_from_output(
                        model(torch.from_numpy(transform(rows, features))).squeeze(1),
                        target_transform,
                    )
                np.testing.assert_array_equal(actual, expected.numpy())

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "MLflow is not installed")
    def test_local_mlflow_records_parameters_metrics_and_artifacts(self):
        from mlflow.tracking import MlflowClient

        tracking_uri = (self.root / "mlflow-tracking").as_uri()
        output = self.root / "tracked-run"
        completed = subprocess.run([
            sys.executable, "-m", "src.train", "--data", str(self.prepared),
            "--output", str(output), "--epochs", "1", "--width", "8",
            "--threads", "1", "--global-batch", "128", "--evaluate-test",
        ], cwd=ROOT, capture_output=True, text=True, timeout=60,
            env={**os.environ, "MLFLOW_TRACKING_URI": tracking_uri})
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        client = MlflowClient(tracking_uri=tracking_uri)
        runs = client.search_runs(["0"])
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.data.params["world_size"], "1")
        self.assertEqual(run.data.params["target_transform"], "log1p")
        metadata = json.loads((output / "run.json").read_text())
        self.assertEqual(
            run.data.metrics["validation_rmse"], metadata["metrics"]["validation_rmse"]
        )
        self.assertEqual(run.data.metrics["test_count"], metadata["metrics"]["test_count"])
        self.assertEqual(
            {artifact.path for artifact in client.list_artifacts(run.info.run_id, "coursework")},
            {f"coursework/{path.name}" for path in output.iterdir()},
        )
        history = client.get_metric_history(run.info.run_id, "validation_rmse")
        self.assertEqual([point.step for point in history], [1, 2])

    @unittest.skipUnless(DDP_AVAILABLE, DDP_SKIP_REASON)
    def test_two_process_training_matches_single_process_for_both_transforms(self):
        import torch

        for target_transform in ("log1p", "sqrt"):
            with self.subTest(target_transform=target_transform):
                single = self.train_fixture(target_transform)
                ddp = self.train_fixture(target_transform, distributed=True)
                one, two = [json.loads((path / "run.json").read_text()) for path in (single, ddp)]
                self.assertEqual(two["world_size"], 2)
                self.assertEqual(two["node_count"], 1)  # Local DDP does not prove Azure multi-node.
                self.assertEqual({worker["rank"] for worker in two["ranks"]}, {0, 1})
                self.assertEqual(one["metrics"]["test_count"], two["metrics"]["test_count"])
                self.assertEqual(one["samples_per_epoch"], two["samples_per_epoch"])
                checkpoints = [
                    torch.load(path / "model.pt", weights_only=True)
                    for path in (single, ddp)
                ]
                for name, value in checkpoints[0]["state_dict"].items():
                    torch.testing.assert_close(
                        value, checkpoints[1]["state_dict"][name], rtol=1e-4, atol=1e-6
                    )

    @unittest.skipUnless(DDP_AVAILABLE, DDP_SKIP_REASON)
    def test_distributed_local_failures_exit_without_waiting_for_gloo_timeout(self):
        for failure in ("dataset", "output", "epoch_logging", "evaluation", "artifacts"):
            with self.subTest(failure=failure):
                output = self.root / f"failure-{failure}"
                completed = subprocess.run([
                    sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc_per_node=2", "tests/distributed_worker.py",
                    "--failure", failure, "--data", str(self.prepared), "--output", str(output),
                ], cwd=ROOT, capture_output=True, text=True, timeout=45,
                    env={**os.environ, "OMP_NUM_THREADS": "1"})
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("injected", completed.stderr)
                markers = list(output.parent.glob(f"{output.name}-rank-*.json"))
                self.assertEqual(len(markers), 2)
                for marker in markers:
                    self.assertFalse(json.loads(marker.read_text())["group_initialized"])


if __name__ == "__main__":
    unittest.main()
