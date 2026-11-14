"""One identical model/schedule on one process or Azure multi-node CPU DDP."""
import argparse
import copy
import json
import os
import platform
import resource
import socket
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from src.data import digest, global_batches, json_write


def model_for(features, width):
    return nn.Sequential(
        nn.Linear(features, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 1),
    )


def training_target(prices, target_transform):
    if target_transform == "log1p":
        return torch.log1p(prices).float()
    if target_transform == "sqrt":
        return prices.sqrt().float() / 10
    raise ValueError(f"Unknown target transform: {target_transform}")


def price_from_output(output, target_transform="log1p"):
    if target_transform == "log1p":
        return torch.expm1(output.double()).clamp_min(0)
    if target_transform == "sqrt":
        return output.double().clamp_min(0).square() * 100
    raise ValueError(f"Unknown target transform: {target_transform}")


def reduce_max(value, world):
    t = torch.tensor(value, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def barrier(world):
    if world > 1:
        dist.barrier()


@torch.no_grad()
def evaluate(model, x, y, rank, world, target_transform="log1p"):
    """Strided evaluation has no padding; reduce sums/count once across ranks."""
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64)
    indices = np.arange(rank, len(y), world)
    for part in range(0, len(indices), 1024):
        ids = indices[part:part + 1024]
        # The inverse transform has no fitted/test-dependent clipping threshold.
        pred = price_from_output(model(x[ids]).squeeze(1), target_transform)
        error = pred - y[ids]
        totals += torch.stack((error.abs().sum(), error.square().sum(), torch.tensor(float(len(ids)))))
    if world > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    if totals[2] != len(y) or not torch.isfinite(totals).all():
        raise RuntimeError("Invalid evaluation count or non-finite predictions")
    return {"mae": (totals[0] / totals[2]).item(),
            "rmse": torch.sqrt(totals[1] / totals[2]).item(), "count": int(totals[2])}


def run(args):
    start = time.perf_counter()
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("RANK", "0"))
    if min(args.epochs, args.width, args.threads, args.global_batch) < 1 or args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Invalid training parameters")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if world > 1:
        dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    setup_seconds = reduce_max(time.perf_counter() - start, world)
    data_start = time.perf_counter()
    data_path = Path(args.data)
    manifest = json.loads((data_path / "manifest.json").read_text())
    for filename, expected in manifest["files"].items():
        if digest(data_path / filename) != expected:
            raise ValueError(f"Dataset checksum failed: {filename}")
    data = {}
    needed = ("train", "validation", "test") if args.evaluate_test else ("train", "validation")
    for split in needed:
        with np.load(data_path / f"{split}.npz", allow_pickle=False) as archive:
            data[split] = (torch.from_numpy(archive["x"]), torch.from_numpy(archive["y"]))
    x_train, y_train = data["train"]
    targets = training_target(y_train, args.target_transform)
    # Validate before starting any DDP collective in the optimization loop.
    next(global_batches(len(y_train), args.global_batch, world, rank, args.seed))
    model = model_for(x_train.shape[1], args.width)
    training_model = DistributedDataParallel(model) if world > 1 else model
    optimizer = torch.optim.AdamW(
        training_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.MSELoss()
    load_seconds = reduce_max(time.perf_counter() - data_start, world)
    evidence = {"rank": rank, "world_size": world, "hostname": socket.gethostname(),
                "node_rank": os.getenv("NODE_RANK"), "pid": os.getpid(), "backend": "gloo" if world > 1 else "none"}
    ranks = [None] * world
    if world > 1:
        dist.all_gather_object(ranks, evidence)
    else:
        ranks = [evidence]
    print(json.dumps({"distributed_evidence": evidence}), flush=True)
    out = Path(args.output)
    tracker = None
    if rank == 0:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Output directory not empty; choose a new run directory")
        out.mkdir(parents=True, exist_ok=True)
        if not args.no_mlflow:
            import mlflow
            tracker = mlflow
            if not tracker.active_run():
                tracker.start_run()
            tracker.log_params({k: v for k, v in vars(args).items()})
            tracker.log_params({"world_size": world, "dataset_sha256": digest(data_path / "manifest.json"),
                                "dataset_kind": manifest["dataset_kind"], "currency": manifest["currency"]})
    barrier(world)
    loop_start, train_seconds, best_rmse, best_state, best_epoch = time.perf_counter(), 0.0, float("inf"), None, 0
    history = []
    for epoch in range(args.epochs):
        training_model.train()
        barrier(world)
        epoch_start = time.perf_counter()
        for batch_indices in global_batches(len(y_train), args.global_batch, world, rank, args.seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            predictions = training_model(x_train[batch_indices]).squeeze(1)
            loss = loss_fn(predictions, targets[batch_indices])
            loss.backward()
            optimizer.step()
        train_seconds += reduce_max(time.perf_counter() - epoch_start, world)
        # Call unwrapped model: evaluation ranks may have different batch counts.
        metrics = evaluate(model, *data["validation"], rank, world, args.target_transform)
        if metrics["rmse"] < best_rmse:
            best_rmse, best_state, best_epoch = metrics["rmse"], copy.deepcopy(model.state_dict()), epoch + 1
        record = {"epoch": epoch + 1, "validation_rmse": metrics["rmse"], "validation_mae": metrics["mae"]}
        history.append(record)
        if rank == 0:
            print(json.dumps(record), flush=True)
            if tracker:
                tracker.log_metrics({k: v for k, v in record.items() if k != "epoch"}, step=epoch + 1)
    loop_seconds = reduce_max(time.perf_counter() - loop_start, world)
    model.load_state_dict(best_state)
    final_metrics = {"validation_rmse": best_rmse, "best_epoch": best_epoch}
    if args.evaluate_test:
        final_metrics.update({f"test_{k}": v for k, v in
                              evaluate(model, *data["test"], rank, world, args.target_transform).items()})
    usage = resource.getrusage(resource.RUSAGE_SELF)
    local_resources = {**evidence, "process_cpu_seconds": usage.ru_utime + usage.ru_stime,
                       "peak_process_rss_mb": usage.ru_maxrss / 1024.0}
    resources = [None] * world
    if world > 1:
        dist.all_gather_object(resources, local_resources)
    else:
        resources = [local_resources]
    runtime_seconds = reduce_max(time.perf_counter() - start, world)
    if rank == 0:
        config = {k: v for k, v in vars(args).items() if k not in ("data", "output", "no_mlflow", "evaluate_test")}
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            commit = os.getenv("COURSEWORK_GIT_COMMIT", "unknown")
        result = {"config": config, "dataset_sha256": digest(data_path / "manifest.json"),
                  "dataset_kind": manifest["dataset_kind"], "currency": manifest["currency"],
                  "metrics": final_metrics, "world_size": world, "node_count": len({r["hostname"] for r in ranks}),
                  "ranks": resources, "job_name": os.getenv("AZUREML_RUN_ID", "local"), "git_commit": commit,
                  "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
                  "timing": {"process_group_setup_seconds": setup_seconds, "load_and_model_setup_seconds": load_seconds,
                             "train_seconds": train_seconds, "train_validation_loop_seconds": loop_seconds,
                             "script_seconds_before_artifact_upload": runtime_seconds},
                  "samples_per_epoch": len(y_train) // args.global_batch * args.global_batch,
                  "dropped_train_samples_per_epoch": len(y_train) % args.global_batch}
        torch.save({"state_dict": best_state, "input_features": x_train.shape[1], "width": args.width,
                    "target_transform": args.target_transform,
                    "dataset_sha256": result["dataset_sha256"]}, out / "model.pt")
        json_write(out / "run.json", result)
        json_write(out / "history.json", history)
        (out / "features.json").write_bytes((data_path / "features.json").read_bytes())
        (out / "manifest.json").write_bytes((data_path / "manifest.json").read_bytes())
        (out / "pip-freeze.txt").write_text(subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True))
        if tracker:
            tracker.log_metrics(final_metrics, step=args.epochs + 1)
            tracker.log_metrics(result["timing"])
            tracker.log_artifacts(str(out), artifact_path="coursework")
            tracker.end_run()
    barrier(world)
    if world > 1:
        dist.destroy_process_group()


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", default="outputs")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--global-batch", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--target-transform", choices=["log1p", "sqrt"], default="log1p")
    p.add_argument("--evaluate-test", action="store_true")
    p.add_argument("--no-mlflow", action="store_true", help="For offline software checks")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
