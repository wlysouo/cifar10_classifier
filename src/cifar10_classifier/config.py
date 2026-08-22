"""Load and validate project configuration from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class DataConfig:
    directory: str = "data"
    validation_size: int = 5_000
    num_workers: int = 0
    mean: tuple[float, ...] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, ...] = (0.2470, 0.2435, 0.2616)


@dataclass
class ModelConfig:
    architecture: str = "baseline"
    num_classes: int = 10
    dropout: float = 0.30


@dataclass
class TrainingConfig:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    lr_milestones: tuple[int, ...] = (8, 12)
    lr_gamma: float = 0.1


@dataclass
class OutputConfig:
    model_path: str = "models/best_cifar10_cnn.pth"


@dataclass
class AppConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    output: OutputConfig


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"配置项 '{name}' 必须是一个映射。")
    return value


def config_from_dict(raw: dict[str, Any]) -> AppConfig:
    """Create and validate an application config from a plain dictionary."""
    if not isinstance(raw, dict):
        raise ValueError("配置的顶层必须是一个映射。")

    data_raw = _section(raw, "data")
    model_raw = _section(raw, "model")
    training_raw = _section(raw, "training")
    output_raw = _section(raw, "output")

    data = DataConfig(
        directory=str(data_raw.get("directory", "data")),
        validation_size=int(data_raw.get("validation_size", 5_000)),
        num_workers=int(data_raw.get("num_workers", 0)),
        mean=tuple(float(value) for value in data_raw.get("mean", DataConfig.mean)),
        std=tuple(float(value) for value in data_raw.get("std", DataConfig.std)),
    )
    model = ModelConfig(
        architecture=str(model_raw.get("architecture", "baseline")),
        num_classes=int(model_raw.get("num_classes", 10)),
        dropout=float(model_raw.get("dropout", 0.30)),
    )
    training = TrainingConfig(
        seed=int(training_raw.get("seed", 42)),
        epochs=int(training_raw.get("epochs", 20)),
        batch_size=int(training_raw.get("batch_size", 128)),
        learning_rate=float(training_raw.get("learning_rate", 0.001)),
        weight_decay=float(training_raw.get("weight_decay", 0.0001)),
        lr_milestones=tuple(
            int(value) for value in training_raw.get("lr_milestones", [8, 12])
        ),
        lr_gamma=float(training_raw.get("lr_gamma", 0.1)),
    )
    output = OutputConfig(
        model_path=str(output_raw.get("model_path", "models/best_cifar10_cnn.pth"))
    )

    _validate(data, model, training)
    return AppConfig(data=data, model=model, training=training, output=output)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Read a YAML file, apply defaults, and validate important constraints."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    return config_from_dict(raw)


def _validate(data: DataConfig, model: ModelConfig, training: TrainingConfig) -> None:
    if not 0 < data.validation_size < 50_000:
        raise ValueError("data.validation_size 必须在 1 到 49999 之间。")
    if data.num_workers < 0:
        raise ValueError("data.num_workers 不能小于 0。")
    if len(data.mean) != 3 or len(data.std) != 3:
        raise ValueError("CIFAR-10 是 RGB 图像，mean 和 std 必须各包含 3 个值。")
    if any(value <= 0 for value in data.std):
        raise ValueError("data.std 必须大于 0。")
    if model.num_classes < 2:
        raise ValueError("model.num_classes 必须至少为 2。")
    if not 0 <= model.dropout < 1:
        raise ValueError("model.dropout 必须在 [0, 1) 范围内。")
    if training.epochs < 1:
        raise ValueError("training.epochs 必须至少为 1。")
    if training.batch_size < 1:
        raise ValueError("training.batch_size 必须至少为 1。")
    if training.learning_rate <= 0:
        raise ValueError("training.learning_rate 必须大于 0。")
    if training.weight_decay < 0:
        raise ValueError("training.weight_decay 不能小于 0。")
    if any(milestone < 1 for milestone in training.lr_milestones):
        raise ValueError("training.lr_milestones 中的轮次必须至少为 1。")
    if tuple(sorted(training.lr_milestones)) != training.lr_milestones:
        raise ValueError("training.lr_milestones 必须按升序排列。")
    if not 0 < training.lr_gamma <= 1:
        raise ValueError("training.lr_gamma 必须在 (0, 1] 范围内。")
    valid_architectures = {"baseline", "batchnorm", "residual"}
    if model.architecture not in valid_architectures:
        raise ValueError(
            f"model.architecture 必须是以下之一：{sorted(valid_architectures)}"
        )


def project_path(value: str | Path) -> Path:
    """Resolve configuration paths relative to the project root."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
