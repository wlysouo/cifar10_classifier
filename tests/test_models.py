from __future__ import annotations

import pytest
import torch

from cifar10_classifier.model import create_model


@pytest.mark.parametrize("architecture", ["baseline", "batchnorm", "residual"])
def test_model_output_shape(architecture: str) -> None:
    model = create_model(architecture, num_classes=10, dropout=0.3)
    inputs = torch.zeros(2, 3, 32, 32)
    assert model(inputs).shape == (2, 10)
