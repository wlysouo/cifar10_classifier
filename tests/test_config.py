from __future__ import annotations

import pytest

from cifar10_classifier.config import config_from_dict, load_config


def test_default_config_is_valid() -> None:
    config = load_config()
    assert config.model.architecture == "baseline"
    assert len(config.data.mean) == 3
    assert config.model.num_classes == 10


def test_unknown_architecture_is_rejected() -> None:
    with pytest.raises(ValueError, match="model.architecture"):
        config_from_dict({"model": {"architecture": "unknown"}})
