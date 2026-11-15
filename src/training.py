import argparse
import copy
import json
import time
from dataclasses import dataclass
from types import ModuleType

import torch
from torch import nn

from src.data import global_batches
from src.dataset import TensorSplit
from src.distributed import ProcessInfo, barrier, reduce_max, synchronized_errors
from src.evaluation import evaluate


@dataclass
class TrainingResult:
    """The selected weights and the evidence collected during the epoch loop."""

    best_state: dict[str, torch.Tensor]
    best_rmse: float
    best_epoch: int
    history: list[dict]
    train_seconds: float
    loop_seconds: float


def configure_optimization(
    model: nn.Module, learning_rate: float, weight_decay: float
) -> tuple[torch.optim.AdamW, nn.MSELoss]:
    """Use the original AdamW defaults and mean MSE on transformed targets."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    return optimizer, nn.MSELoss()


def train_one_epoch(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    global_batch: int,
    process: ProcessInfo,
    seed: int,
) -> float:
    """Train on disjoint pieces of identical full global batches on every rank.

    Equal local batch sizes let DDP's gradient average match the mean loss of
    the global batch. Each rank executes the same number of backward passes.
    """
    model.train()
    barrier(process.world_size)
    epoch_start = time.perf_counter()
    batches = global_batches(
        len(targets), global_batch, process.world_size, process.rank, seed
    )
    for batch_indices in batches:
        optimizer.zero_grad(set_to_none=True)
        predictions = model(features[batch_indices]).squeeze(1)
        loss = loss_function(predictions, targets[batch_indices])
        loss.backward()
        optimizer.step()
    return reduce_max(time.perf_counter() - epoch_start, process.world_size)


def log_epoch(record: dict, tracker: ModuleType | None) -> None:
    """Print and track validation values on rank zero after every epoch."""
    print(json.dumps(record), flush=True)
    if tracker is not None:
        tracker.log_metrics(
            {name: value for name, value in record.items() if name != "epoch"},
            step=record["epoch"],
        )


def train_model(
    model: nn.Module,
    training_model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    validation_data: TensorSplit,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    args: argparse.Namespace,
    process: ProcessInfo,
    tracker: ModuleType | None = None,
) -> TrainingResult:
    """Keep the first strictly best validation RMSE checkpoint on every rank."""
    loop_start = time.perf_counter()
    train_seconds = 0.0
    best_rmse = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    for epoch_index in range(args.epochs):
        train_seconds += train_one_epoch(
            model=training_model,
            features=features,
            targets=targets,
            optimizer=optimizer,
            loss_function=loss_function,
            global_batch=args.global_batch,
            process=process,
            seed=args.seed + epoch_index,
        )
        metrics = evaluate(
            model, *validation_data, process.rank, process.world_size,
            args.target_transform,
        )
        with synchronized_errors(process.world_size, "Checkpoint selection and epoch logging"):
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch_index + 1
            record = {
                "epoch": epoch_index + 1,
                "validation_rmse": metrics["rmse"],
                "validation_mae": metrics["mae"],
            }
            history.append(record)
            if process.is_main:
                log_epoch(record, tracker)

    loop_seconds = reduce_max(time.perf_counter() - loop_start, process.world_size)
    with synchronized_errors(process.world_size, "Restoring the best checkpoint"):
        if best_state is None:
            raise RuntimeError("No finite validation RMSE was available to select a checkpoint")
        model.load_state_dict(best_state)
    return TrainingResult(
        best_state=best_state,
        best_rmse=best_rmse,
        best_epoch=best_epoch,
        history=history,
        train_seconds=train_seconds,
        loop_seconds=loop_seconds,
    )
