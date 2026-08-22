"""Small shared utilities for reproducible training."""

from __future__ import annotations

import random

import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Set random seeds used by Python and PyTorch."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use a CUDA GPU when one is available; otherwise use the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters updated by the optimizer."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
