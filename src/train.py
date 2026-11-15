import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

from src.artifacts import (
    build_run_metadata,
    finish_tracking,
    prepare_output_directory,
    save_training_artifacts,
    start_tracking,
)
from src.data import global_batches
from src.dataset import load_manifest, load_training_data
from src.distributed import (
    barrier,
    destroy_process_group,
    gather_objects,
    initialize_process_group,
    process_info_from_environment,
    process_resources,
    rank_evidence,
    reduce_max,
    synchronized_errors,
)
from src.evaluation import evaluate
from src.model import model_for, price_from_output, training_target
from src.training import configure_optimization, train_model


def validate_arguments(args: argparse.Namespace) -> None:
    """Reject invalid settings without changing the defaults or supported CLI."""
    for name in ("epochs", "width", "threads", "global_batch"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if args.target_transform not in ("log1p", "sqrt"):
        raise ValueError(f"Unknown target transform: {args.target_transform}")


def configure_reproducibility(args: argparse.Namespace) -> None:
    """Apply the original CPU thread, seed, and deterministic-algorithm settings."""
    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)


def run(args: argparse.Namespace) -> None:
    start = time.perf_counter()
    process = process_info_from_environment()
    tracker = None
    failed = True
    try:
        validate_arguments(args)
        configure_reproducibility(args)
        initialize_process_group(process)
        setup_seconds = reduce_max(time.perf_counter() - start, process.world_size)
        data_start = time.perf_counter()
        with synchronized_errors(process.world_size, "Dataset and model loading"):
            data_directory = Path(args.data)
            manifest = load_manifest(data_directory)
            data = load_training_data(data_directory, manifest, args.evaluate_test)
            train_features, train_prices = data["train"]
            targets = training_target(train_prices, args.target_transform)
            next(global_batches(
                len(train_prices), args.global_batch, process.world_size,
                process.rank, args.seed,
            ))
            model = model_for(train_features.shape[1], args.width)

        training_model = DistributedDataParallel(model) if process.world_size > 1 else model
        with synchronized_errors(process.world_size, "Optimizer setup"):
            optimizer, loss_function = configure_optimization(
                training_model, args.learning_rate, args.weight_decay
            )
        load_seconds = reduce_max(time.perf_counter() - data_start, process.world_size)
        with synchronized_errors(process.world_size, "Output directory and MLflow setup"):
            evidence = rank_evidence(process)
            print(json.dumps({"distributed_evidence": evidence}), flush=True)
            if process.is_main:
                prepare_output_directory(Path(args.output))
                tracker = start_tracking(args, manifest, process.world_size)
        barrier(process.world_size)

        result = train_model(
            model=model,
            training_model=training_model,
            features=train_features,
            targets=targets,
            validation_data=data["validation"],
            optimizer=optimizer,
            loss_function=loss_function,
            args=args,
            process=process,
            tracker=tracker,
        )
        metrics = {"validation_rmse": result.best_rmse, "best_epoch": result.best_epoch}
        if args.evaluate_test:
            test_metrics = evaluate(
                model, *data["test"], process.rank, process.world_size,
                args.target_transform,
            )
            metrics.update({f"test_{name}": value for name, value in test_metrics.items()})
        with synchronized_errors(process.world_size, "Resource measurement"):
            local_resources = process_resources(evidence)
        resources = gather_objects(local_resources, process.world_size)
        runtime_seconds = reduce_max(time.perf_counter() - start, process.world_size)
        timing = {
            "process_group_setup_seconds": setup_seconds,
            "load_and_model_setup_seconds": load_seconds,
            "train_seconds": result.train_seconds,
            "train_validation_loop_seconds": result.loop_seconds,
            "script_seconds_before_artifact_upload": runtime_seconds,
        }
        with synchronized_errors(process.world_size, "Artifact saving and MLflow upload"):
            if process.is_main:
                metadata = build_run_metadata(
                    args, manifest, resources, metrics, timing, len(train_prices)
                )
                save_training_artifacts(args, result, metadata, train_features.shape[1], tracker)
                finish_tracking(tracker)
        barrier(process.world_size)
        failed = False
    finally:
        try:
            finish_tracking(tracker, failed=failed)
        except Exception as error:
            warnings.warn(f"Could not close MLflow run: {error}", RuntimeWarning)
        finally:
            destroy_process_group(process)


def parser() -> argparse.ArgumentParser:
    """Return the existing CLI with unchanged argument names and defaults."""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--data", required=True)
    argument_parser.add_argument("--output", default="outputs")
    argument_parser.add_argument("--epochs", type=int, default=30)
    argument_parser.add_argument("--global-batch", type=int, default=128)
    argument_parser.add_argument("--width", type=int, default=128)
    argument_parser.add_argument("--learning-rate", type=float, default=0.001)
    argument_parser.add_argument("--weight-decay", type=float, default=0.0001)
    argument_parser.add_argument("--seed", type=int, default=42)
    argument_parser.add_argument("--threads", type=int, default=2)
    argument_parser.add_argument(
        "--target-transform", choices=["log1p", "sqrt"], default="log1p"
    )
    argument_parser.add_argument("--evaluate-test", action="store_true")
    argument_parser.add_argument(
        "--no-mlflow", action="store_true", help="For offline software checks"
    )
    return argument_parser


if __name__ == "__main__":
    run(parser().parse_args())
