"""Focused tests for model math, validation, compatibility, and failure handling."""

import csv
import importlib.util
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.data import REQUIRED, digest, fit_features, prepare

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    from torch import nn
    from src import distributed, evaluation, train, training
    from src.artifacts import prepare_output_directory, save_checkpoint, start_tracking
    from src.dataset import load_manifest, load_training_data
    from src.model import model_for, price_from_output, training_target
    from src.predict import load_input_data, load_model, predict_prices, save_predictions


def fixture_rows():
    return [
        dict(zip(REQUIRED, [
            f"work-{index // 2}", str(100 + index), str(1950 + index), str(400 + index),
            f"artist-{index % 5}", "etching", "signed", "good",
        ]))
        for index in range(80)
    ]


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class ModelAndEvaluationTests(unittest.TestCase):
    def test_architecture_and_exact_target_formulas(self):
        model = model_for(12, 8)
        self.assertEqual(
            [type(layer) for layer in model],
            [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear],
        )
        linear_dimensions = [
            (layer.in_features, layer.out_features)
            for layer in model if isinstance(layer, nn.Linear)
        ]
        self.assertEqual(linear_dimensions, [(12, 8), (8, 8), (8, 1)])
        self.assertEqual(
            list(model.state_dict()),
            ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"],
        )
        prices = torch.tensor([0, 1, 90, 35000, 1e8], dtype=torch.float64)
        outputs = torch.tensor([-10, -1, 0, 1, 5, 10], dtype=torch.float32)
        self.assertTrue(torch.equal(training_target(prices, "log1p"), prices.log1p().float()))
        self.assertTrue(torch.equal(training_target(prices, "sqrt"), prices.sqrt().float() / 10))
        self.assertTrue(torch.equal(
            price_from_output(outputs), outputs.double().expm1().clamp_min(0)
        ))
        self.assertTrue(torch.equal(
            price_from_output(outputs, "sqrt"),
            outputs.double().clamp_min(0).square() * 100,
        ))

    def test_optimizer_and_loss_defaults(self):
        optimizer, loss_function = training.configure_optimization(model_for(2, 4), 0.003, 0.0005)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(optimizer.defaults["lr"], 0.003)
        self.assertEqual(optimizer.defaults["weight_decay"], 0.0005)
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.999))
        self.assertIsInstance(loss_function, nn.MSELoss)
        self.assertEqual(loss_function.reduction, "mean")

    def test_metrics_are_computed_on_price_scale(self):
        features = torch.tensor([[-1.0], [0.0], [1.0], [3.0]])
        prices = torch.tensor([0, 1, 4, 9], dtype=torch.float64)
        for target_transform in ("log1p", "sqrt"):
            errors = price_from_output(features.squeeze(1), target_transform) - prices
            metrics = evaluation.evaluate(nn.Identity(), features, prices, 0, 1, target_transform)
            self.assertEqual(metrics["count"], 4)
            self.assertEqual(metrics["mae"], errors.abs().mean().item())
            self.assertEqual(metrics["rmse"], errors.square().mean().sqrt().item())

    def test_evaluation_rejects_nonfinite_outputs_and_empty_data(self):
        for features in (torch.tensor([[float("inf")]]), torch.empty((0, 1))):
            with self.assertRaisesRegex(RuntimeError, "Invalid evaluation"):
                evaluation.evaluate(nn.Identity(), features, torch.zeros(len(features)), 0, 1)

    def test_distributed_evaluation_partition_and_reduction_with_mocked_collectives(self):
        # This verifies local partition/aggregation logic, not real DDP execution.
        for sample_count, world_size in ((2051, 2), (3, 5)):
            features = torch.zeros((sample_count, 1))
            prices = torch.arange(sample_count, dtype=torch.float64)
            expected_totals = torch.tensor([prices.sum(), prices.square().sum(), sample_count])
            all_seen = []
            for rank in range(world_size):
                model = Mock()
                expected_indices = list(range(rank, sample_count, world_size))
                features[:, 0] = torch.arange(sample_count)
                # Make the output zero while recording the original sample IDs.
                def zero_outputs(batch):
                    all_seen.extend(batch[:, 0].tolist())
                    return torch.zeros_like(batch)

                model.side_effect = zero_outputs
                with (
                    patch.object(
                        distributed, "gather_objects", return_value=[None] * world_size
                    ),
                    patch.object(evaluation.dist, "all_reduce") as reduce,
                ):
                    reduce.side_effect = lambda totals, op: totals.copy_(expected_totals)
                    metrics = evaluation.evaluate(model, features, prices, rank, world_size)
                self.assertEqual(metrics["count"], sample_count)
                self.assertEqual(metrics["mae"], prices.mean().item())
                self.assertEqual(metrics["rmse"], prices.square().mean().sqrt().item())
                seen = [
                    value for call in model.call_args_list
                    for value in call.args[0][:, 0].tolist()
                ]
                self.assertEqual(seen, expected_indices)
            self.assertEqual(sorted(all_seen), list(range(sample_count)))

    def test_best_checkpoint_keeps_first_tie_and_restores_selected_weights(self):
        model = model_for(2, 4)
        args = train.parser().parse_args(["--data", "unused", "--epochs", "3", "--no-mlflow"])
        selected_state = None

        def update_weights(*args, **kwargs):
            nonlocal selected_state
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(1)
            if selected_state is None:
                selected_state = {name: value.clone() for name, value in model.state_dict().items()}
            return 0.25

        metrics = [{"rmse": value, "mae": 1.0} for value in (3.0, 3.0, 4.0)]
        optimizer, loss_function = training.configure_optimization(model, 0.001, 0.0001)
        with (
            patch.object(training, "train_one_epoch", side_effect=update_weights),
            patch.object(training, "evaluate", side_effect=metrics),
            patch.object(training, "log_epoch"),
        ):
            result = training.train_model(
                model, model, torch.zeros((2, 2)), torch.zeros(2),
                (torch.zeros((2, 2)), torch.zeros(2)), optimizer, loss_function,
                args, distributed.ProcessInfo(0, 1),
            )
        self.assertEqual(result.best_epoch, 1)
        self.assertEqual(result.best_rmse, 3.0)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, selected_state[name]))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class DatasetAndPredictionTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.source = self.root / "fixture.csv"
        self.rows = fixture_rows()
        with self.source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=REQUIRED)
            writer.writeheader()
            writer.writerows(self.rows)
        self.prepared = self.root / "prepared"
        prepare(self.source, self.prepared, "DEMO", kind="synthetic", artist_prior=5)

    def test_manifest_checks_every_file_and_requires_checksums(self):
        manifest = load_manifest(self.prepared)
        self.assertEqual(
            set(load_training_data(self.prepared, manifest, False)), {"train", "validation"}
        )
        self.assertEqual(
            set(load_training_data(self.prepared, manifest, True)),
            {"train", "validation", "test"},
        )
        (self.prepared / "test.npz").write_bytes(b"corrupted unused test split")
        with self.assertRaisesRegex(ValueError, "checksum failed: test.npz"):
            load_manifest(self.prepared)
        manifest["files"].pop("test.npz")
        (self.prepared / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "missing checksums"):
            load_manifest(self.prepared)

    def test_malformed_split_is_rejected_even_with_updated_checksum(self):
        cases = (
            (np.ones((2, 3), dtype=np.float32), np.ones(3), "matching"),
            (np.full((2, 3), np.nan, dtype=np.float32), np.ones(2), "non-finite"),
            (np.ones((2, 3), dtype=np.float32), np.array([-1.0, 1.0]), "negative"),
            (np.ones((0, 3), dtype=np.float32), np.ones(0), "no samples"),
        )
        for features, prices, message in cases:
            with self.subTest(message=message):
                np.savez(self.prepared / "train.npz", x=features, y=prices)
                manifest = json.loads((self.prepared / "manifest.json").read_text())
                manifest["files"]["train.npz"] = digest(self.prepared / "train.npz")
                (self.prepared / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, message):
                    load_training_data(self.prepared, load_manifest(self.prepared), False)

    def test_count_and_feature_width_mismatch_are_rejected(self):
        manifest = load_manifest(self.prepared)
        manifest["counts"]["train"] += 1
        with self.assertRaisesRegex(ValueError, "count differs"):
            load_training_data(self.prepared, manifest, False)
        manifest["counts"]["train"] -= 1
        with np.load(self.prepared / "validation.npz") as archive:
            features, prices = archive["x"][:, :-1], archive["y"]
        np.savez(self.prepared / "validation.npz", x=features, y=prices)
        with self.assertRaisesRegex(ValueError, "Feature count in validation"):
            load_training_data(self.prepared, manifest, False)

    def test_checkpoint_round_trip_and_legacy_transform_default(self):
        from src.data import transform

        features = fit_features(self.rows)
        (self.root / "features.json").write_text(json.dumps(features))
        input_features = transform(self.rows[:1], features).shape[1]
        original_model = model_for(input_features, 8)
        for target_transform in ("log1p", "sqrt"):
            save_checkpoint(
                self.root / "model.pt", original_model.state_dict(), input_features,
                8, target_transform, "test-digest",
            )
            model, checkpoint, saved_features = load_model(self.root)
            self.assertEqual(checkpoint["dataset_sha256"], "test-digest")
            self.assertEqual(saved_features, features)
            with torch.no_grad():
                inputs = torch.ones((1, input_features))
                self.assertTrue(torch.equal(original_model(inputs), model(inputs)))
            predictions = predict_prices(model, checkpoint, self.rows[:2], saved_features)
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in predictions))
        checkpoint = torch.load(self.root / "model.pt", weights_only=True)
        checkpoint.pop("target_transform")
        checkpoint.pop("dataset_sha256")
        torch.save(checkpoint, self.root / "model.pt")
        model, legacy_checkpoint, saved_features = load_model(self.root)
        expected = predict_prices(
            model, {**legacy_checkpoint, "target_transform": "log1p"},
            self.rows[:2], saved_features,
        )
        self.assertEqual(
            predict_prices(model, legacy_checkpoint, self.rows[:2], saved_features), expected
        )

    def test_csv_validation_missing_columns_empty_and_short_rows(self):
        invalid_cases = (
            ("artist\nexample\n", "Missing required"),
            (",".join(REQUIRED) + "\n", "empty"),
            (",".join(REQUIRED) + "\nwork,100,1980\n", "row 2"),
        )
        for content, message in invalid_cases:
            self.source.write_text(content)
            with self.assertRaisesRegex(ValueError, message):
                load_input_data(self.source)
        self.source.write_text(
            "\ufeffyear,area,artist,technique,signature,condition\n,,unknown,print,,\n",
            encoding="utf-8",
        )
        self.assertEqual(len(load_input_data(self.source)), 1)

    def test_checkpoint_and_encoder_validation_errors(self):
        from src.data import transform

        with self.assertRaisesRegex(FileNotFoundError, "Required model artifact"):
            load_model(self.root)
        features = fit_features(self.rows)
        input_features = transform(self.rows[:1], features).shape[1]
        features_path = self.root / "features.json"
        features_path.write_text(json.dumps(features))
        checkpoint_path = self.root / "model.pt"
        torch.save({"width": 8}, checkpoint_path)
        with self.assertRaisesRegex(ValueError, "Checkpoint must contain"):
            load_model(self.root)
        save_checkpoint(
            checkpoint_path, model_for(input_features, 8).state_dict(),
            input_features, 8, "unknown", "test-digest",
        )
        with self.assertRaisesRegex(ValueError, "Unknown target transform"):
            load_model(self.root)
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        checkpoint["target_transform"] = "log1p"
        checkpoint["input_features"] += 1
        torch.save(checkpoint, checkpoint_path)
        with self.assertRaisesRegex(ValueError, "Saved features produce"):
            load_model(self.root)
        features["vocabulary"].pop("artist")
        features_path.write_text(json.dumps(features))
        with self.assertRaisesRegex(ValueError, "Incomplete saved feature"):
            load_model(self.root)

    def test_prediction_rejects_nonfinite_model_outputs(self):
        from src.data import transform

        features = fit_features(self.rows)
        input_features = transform(self.rows[:1], features).shape[1]
        model = Mock(return_value=torch.full((2, 1), float("inf")))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            predict_prices(
                model, {"input_features": input_features}, self.rows[:2], features
            )

    def test_csv_format_and_identifier_fallback(self):
        rows = [{"artwork_id": "named"}, {"artwork_id": ""}, {}]
        output = self.root / "prices.csv"
        save_predictions(rows, [0.0, 1.5, 99.0], output)
        with output.open() as stream:
            self.assertEqual(list(csv.reader(stream)), [
                ["artwork_id", "predicted_price"], ["named", "0.0"],
                ["1", "1.5"], ["2", "99.0"],
            ])
        for invalid in ([1.0], [0, -1, 2], [0, float("nan"), 2]):
            with self.assertRaises(ValueError):
                save_predictions(rows, invalid, output)

    def test_existing_output_directory_is_preserved(self):
        existing = self.root / "run"
        existing.mkdir()
        marker = existing / "existing.txt"
        marker.write_text("preserve me")
        with self.assertRaisesRegex(ValueError, "not empty"):
            prepare_output_directory(existing)
        self.assertEqual(marker.read_text(), "preserve me")


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class FailureHandlingTests(unittest.TestCase):
    def test_synchronized_errors_propagate_local_and_remote_failures(self):
        with patch.object(
            distributed, "gather_objects", return_value=["ValueError: failed output", None]
        ) as gather:
            with self.assertRaisesRegex(
                RuntimeError, "rank 0: ValueError: failed output"
            ) as raised:
                with distributed.synchronized_errors(2, "Setup"):
                    raise ValueError("failed output")
            self.assertIsInstance(raised.exception.__cause__, ValueError)
            gather.assert_called_once_with("ValueError: failed output", 2)
        with patch.object(distributed, "gather_objects", return_value=[None, "OSError: bad disk"]):
            with self.assertRaisesRegex(RuntimeError, "rank 1: OSError: bad disk"):
                with distributed.synchronized_errors(2, "Artifacts"):
                    pass
        with self.assertRaises(ValueError):
            with distributed.synchronized_errors(1, "Local"):
                raise ValueError("original error")

    def test_process_group_cleanup_on_dataset_failure(self):
        args = train.parser().parse_args(["--data", "missing", "--no-mlflow"])
        with (
            patch.object(
                train, "process_info_from_environment",
                return_value=distributed.ProcessInfo(0, 2),
            ),
            patch.object(train, "configure_reproducibility"),
            patch.object(train, "initialize_process_group"),
            patch.object(train, "reduce_max", return_value=0.0),
            patch.object(
                distributed, "gather_objects", side_effect=lambda value, world: [value, None]
            ),
            patch.object(train, "destroy_process_group") as destroy,
        ):
            with self.assertRaisesRegex(RuntimeError, "Dataset and model loading failed"):
                train.run(args)
        destroy.assert_called_once_with(distributed.ProcessInfo(0, 2))

    def test_destroy_does_not_use_a_barrier(self):
        with (
            patch.object(distributed.dist, "is_initialized", return_value=True),
            patch.object(distributed.dist, "destroy_process_group") as destroy,
            patch.object(distributed.dist, "barrier") as barrier,
        ):
            distributed.destroy_process_group(distributed.ProcessInfo(0, 2))
        destroy.assert_called_once()
        barrier.assert_not_called()

    def test_invalid_hyperparameters_and_rank_environment(self):
        invalid_arguments = (
            ("--epochs", "0"), ("--learning-rate", "nan"), ("--weight-decay", "inf")
        )
        for option, value in invalid_arguments:
            with self.subTest(option=option):
                args = train.parser().parse_args(["--data", "unused", option, value])
                with self.assertRaises(ValueError):
                    train.validate_arguments(args)
        invalid_environments = (
            {"WORLD_SIZE": "0", "RANK": "0"},
            {"WORLD_SIZE": "2", "RANK": "2"},
            {"WORLD_SIZE": "bad", "RANK": "0"},
        )
        for environment in invalid_environments:
            with patch.dict(os.environ, environment):
                with self.assertRaises(ValueError):
                    distributed.process_info_from_environment()

    def test_tracking_setup_failure_closes_active_run(self):
        tracker = Mock()
        tracker.log_params.side_effect = OSError("tracking unavailable")
        args = train.parser().parse_args(["--data", "unused"])
        with patch.dict("sys.modules", {"mlflow": tracker}):
            with self.assertRaisesRegex(OSError, "tracking unavailable"):
                start_tracking(args, {}, 1)
        tracker.end_run.assert_called_once_with(status="FAILED")

    def test_legacy_training_imports_are_still_available(self):
        self.assertIs(train.model_for, model_for)
        self.assertIs(train.training_target, training_target)
        self.assertIs(train.price_from_output, price_from_output)
        self.assertIs(train.evaluate, evaluation.evaluate)
        self.assertIs(train.barrier, distributed.barrier)
        self.assertIs(train.reduce_max, distributed.reduce_max)


if __name__ == "__main__":
    unittest.main()
