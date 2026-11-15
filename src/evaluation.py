import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from src.distributed import synchronized_errors
from src.model import price_from_output


@torch.no_grad()
def evaluate(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    rank: int,
    world: int,
    target_transform: str = "log1p",
) -> dict[str, float | int]:
    """Evaluate each sample once and sum errors/counts across all workers.

    Pass the unwrapped model: ranks can have different numbers of evaluation
    batches, so DDP forwards could introduce unmatched collectives. The original
    x/y/rank/world argument names are retained for existing callers.
    """
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64)
    with synchronized_errors(world, "Evaluation"):
        indices = np.arange(rank, len(y), world)
        for batch_start in range(0, len(indices), 1024):
            batch_indices = indices[batch_start:batch_start + 1024]
            outputs = model(x[batch_indices]).squeeze(1)
            predictions = price_from_output(outputs, target_transform)
            errors = predictions - y[batch_indices]
            totals += torch.stack((
                errors.abs().sum(),
                errors.square().sum(),
                torch.tensor(float(len(batch_indices))),
            ))

    if world > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    if totals[2] != len(y) or not torch.isfinite(totals).all() or totals[2] == 0:
        raise RuntimeError("Invalid evaluation count or non-finite predictions")
    return {
        "mae": (totals[0] / totals[2]).item(),
        "rmse": torch.sqrt(totals[1] / totals[2]).item(),
        "count": int(totals[2]),
    }
