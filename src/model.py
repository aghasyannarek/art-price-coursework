import torch
from torch import nn


def model_for(features: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(features, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 1),
    )


def training_target(prices: torch.Tensor, target_transform: str) -> torch.Tensor:
    if target_transform == "log1p":
        return torch.log1p(prices).float()
    if target_transform == "sqrt":
        return prices.sqrt().float() / 10
    raise ValueError(f"Unknown target transform: {target_transform}")


def price_from_output(
    output: torch.Tensor, target_transform: str = "log1p"
) -> torch.Tensor:
    if target_transform == "log1p":
        return torch.expm1(output.double()).clamp_min(0)
    if target_transform == "sqrt":
        return output.double().clamp_min(0).square() * 100
    raise ValueError(f"Unknown target transform: {target_transform}")
