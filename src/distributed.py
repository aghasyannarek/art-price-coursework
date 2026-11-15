import os
import resource
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterator, TypeVar

import torch
import torch.distributed as dist

CollectedValue = TypeVar("CollectedValue")


@dataclass(frozen=True)
class ProcessInfo:
    """Identify this worker within a local or Azure ML training job."""

    rank: int
    world_size: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def process_info_from_environment() -> ProcessInfo:
    """Read the same RANK/WORLD_SIZE variables supplied by torchrun and Azure."""
    try:
        rank = int(os.getenv("RANK", "0"))
        world_size = int(os.getenv("WORLD_SIZE", "1"))
    except ValueError as error:
        raise ValueError("RANK and WORLD_SIZE must be integers") from error
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("WORLD_SIZE must be positive and 0 <= RANK < WORLD_SIZE")
    return ProcessInfo(rank=rank, world_size=world_size)


def initialize_process_group(process: ProcessInfo) -> None:
    """Initialize CPU DDP with the original ten-minute Gloo timeout."""
    if process.world_size > 1:
        dist.init_process_group("gloo", timeout=timedelta(minutes=10))


def destroy_process_group(process: ProcessInfo) -> None:
    """Release an initialized group on success or failure; never barrier here."""
    if process.world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def reduce_max(value: float, world: int) -> float:
    """Report elapsed time of the slowest worker, as in the original pipeline."""
    reduced_value = torch.tensor(value, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(reduced_value, op=dist.ReduceOp.MAX)
    return reduced_value.item()


def barrier(world: int) -> None:
    """Synchronize distributed workers; single-process execution is a no-op."""
    if world > 1:
        dist.barrier()


def gather_objects(value: CollectedValue, world: int) -> list[CollectedValue]:
    """Collect one small metadata object from each worker in rank order."""
    if world == 1:
        return [value]
    values = [None] * world
    dist.all_gather_object(values, value)
    return values


@contextmanager
def synchronized_errors(world: int, phase: str) -> Iterator[None]:
    """Propagate local Python failures before workers enter the next collective.

    Every rank must enter this block in the same order. Its body must contain
    only local work, never DDP forwards/backwards or other collectives. Those
    operations rely on Gloo's timeout and the launcher's worker supervision if
    a worker crashes. Single-process errors retain their original exception.
    """
    if world == 1:
        yield
        return

    local_error = None
    try:
        yield
    except Exception as error:
        local_error = error

    description = None
    if local_error is not None:
        description = f"{type(local_error).__name__}: {local_error}"
    descriptions = gather_objects(description, world)
    failures = [
        f"rank {rank}: {description}"
        for rank, description in enumerate(descriptions)
        if description is not None
    ]
    if failures:
        raise RuntimeError(f"{phase} failed ({'; '.join(failures)})") from local_error


def rank_evidence(process: ProcessInfo) -> dict:
    """Record worker identity so local processes and physical nodes stay distinct."""
    return {
        "rank": process.rank,
        "world_size": process.world_size,
        "hostname": socket.gethostname(),
        "node_rank": os.getenv("NODE_RANK"),
        "pid": os.getpid(),
        "backend": "gloo" if process.world_size > 1 else "none",
    }


def process_resources(evidence: dict) -> dict:
    """Measure cumulative process CPU time and peak RSS using Linux units."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        **evidence,
        "process_cpu_seconds": usage.ru_utime + usage.ru_stime,
        "peak_process_rss_mb": usage.ru_maxrss / 1024.0,
    }
