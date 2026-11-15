"""Inject one-rank failures for the real Gloo integration test."""

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch.distributed as distributed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluation, train, training


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--failure", required=True)
    argument_parser.add_argument("--data", required=True)
    argument_parser.add_argument("--output", required=True)
    arguments = argument_parser.parse_args()
    rank = int(os.environ["RANK"])
    args = train.parser().parse_args([
        "--data", arguments.data, "--output", arguments.output, "--epochs", "1",
        "--width", "8", "--threads", "1", "--no-mlflow",
    ])
    failure_targets = {
        "dataset": (train, "load_manifest", 1),
        "output": (train, "prepare_output_directory", 0),
        "epoch_logging": (training, "log_epoch", 0),
        "evaluation": (evaluation, "price_from_output", 1),
        "artifacts": (train, "save_training_artifacts", 0),
    }
    module, function_name, failing_rank = failure_targets[arguments.failure]
    original = getattr(module, function_name)

    def injected_failure(*positional, **keywords):
        if rank == failing_rank:
            raise ValueError(f"injected {arguments.failure} failure")
        return original(*positional, **keywords)

    try:
        with patch.object(module, function_name, injected_failure):
            train.run(args)
    finally:
        marker = Path(f"{arguments.output}-rank-{rank}.json")
        marker.write_text(json.dumps({"group_initialized": distributed.is_initialized()}))


if __name__ == "__main__":
    main()
