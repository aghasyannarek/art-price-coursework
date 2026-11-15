import argparse
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from src.data import digest, json_write
from src.training import TrainingResult


def prepare_output_directory(output_directory: Path) -> None:
    """Reserve an empty directory without replacing previous experiment outputs."""
    if output_directory.exists():
        if not output_directory.is_dir() or any(output_directory.iterdir()):
            raise ValueError("Output directory not empty; choose a new run directory")
    output_directory.mkdir(parents=True, exist_ok=True)


def start_tracking(
    args: argparse.Namespace, manifest: dict, world_size: int
) -> ModuleType | None:
    """Join an Azure ML run or start a local MLflow run, unless explicitly disabled."""
    if args.no_mlflow:
        return None
    import mlflow

    try:
        if not mlflow.active_run():
            mlflow.start_run()
        mlflow.log_params(vars(args))
        mlflow.log_params({
            "world_size": world_size,
            "dataset_sha256": digest(Path(args.data) / "manifest.json"),
            "dataset_kind": manifest["dataset_kind"],
            "currency": manifest["currency"],
        })
    except Exception:
        try:
            finish_tracking(mlflow, failed=True)
        except Exception as cleanup_error:
            warnings.warn(f"Could not close MLflow run: {cleanup_error}", RuntimeWarning)
        raise
    return mlflow


def finish_tracking(tracker: ModuleType | None, failed: bool = False) -> None:
    """Close the active run, including a supplied Azure run, as before."""
    if tracker is not None and tracker.active_run():
        tracker.end_run(status="FAILED" if failed else "FINISHED")


def git_commit() -> str:
    """Use the checkout commit or Azure's supplied commit when .git is absent."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return os.getenv("COURSEWORK_GIT_COMMIT", "unknown")


def build_run_metadata(
    args: argparse.Namespace,
    manifest: dict,
    resources: list[dict],
    metrics: dict,
    timing: dict,
    training_size: int,
) -> dict:
    """Keep the original run.json schema for existing reports and Azure jobs."""
    excluded_arguments = {"data", "output", "no_mlflow", "evaluate_test"}
    config = {
        name: value for name, value in vars(args).items()
        if name not in excluded_arguments
    }
    return {
        "config": config,
        "dataset_sha256": digest(Path(args.data) / "manifest.json"),
        "dataset_kind": manifest["dataset_kind"],
        "currency": manifest["currency"],
        "metrics": metrics,
        "world_size": len(resources),
        "node_count": len({worker["hostname"] for worker in resources}),
        "ranks": resources,
        "job_name": os.getenv("AZUREML_RUN_ID", "local"),
        "git_commit": git_commit(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "timing": timing,
        "samples_per_epoch": training_size // args.global_batch * args.global_batch,
        "dropped_train_samples_per_epoch": training_size % args.global_batch,
    }


def save_checkpoint(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    input_features: int,
    width: int,
    target_transform: str,
    dataset_sha256: str,
) -> None:
    """Save the same plain checkpoint dictionary understood by older inference."""
    torch.save({
        "state_dict": state_dict,
        "input_features": input_features,
        "width": width,
        "target_transform": target_transform,
        "dataset_sha256": dataset_sha256,
    }, path)


def save_training_artifacts(
    args: argparse.Namespace,
    result: TrainingResult,
    metadata: dict,
    input_features: int,
    tracker: ModuleType | None,
) -> None:
    """Write all six existing run artifacts, then upload them on rank zero."""
    output_directory = Path(args.output)
    data_directory = Path(args.data)
    save_checkpoint(
        path=output_directory / "model.pt",
        state_dict=result.best_state,
        input_features=input_features,
        width=args.width,
        target_transform=args.target_transform,
        dataset_sha256=metadata["dataset_sha256"],
    )
    json_write(output_directory / "run.json", metadata)
    json_write(output_directory / "history.json", result.history)
    for filename in ("features.json", "manifest.json"):
        (output_directory / filename).write_bytes((data_directory / filename).read_bytes())
    installed_packages = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    (output_directory / "pip-freeze.txt").write_text(installed_packages, encoding="utf-8")
    if tracker is not None:
        tracker.log_metrics(metadata["metrics"], step=args.epochs + 1)
        tracker.log_metrics(metadata["timing"])
        tracker.log_artifacts(str(output_directory), artifact_path="coursework")
