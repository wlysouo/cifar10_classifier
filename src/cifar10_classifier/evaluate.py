"""Evaluate a trained checkpoint on the CIFAR-10 test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .config import config_from_dict, project_path
from .dataset import CIFAR10_CLASSES, create_test_loader
from .model import create_model
from .train import evaluate
from .utils import get_device, set_seed


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评估 CIFAR-10 checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint 路径")
    parser.add_argument("--output", type=Path, help="可选的 JSON 结果保存路径")
    return parser


def run(checkpoint_path: Path, output_path: Path | None = None) -> dict[str, object]:
    device = get_device()
    resolved_checkpoint = project_path(checkpoint_path)
    checkpoint = torch.load(resolved_checkpoint, map_location=device, weights_only=True)
    if "config" not in checkpoint:
        raise ValueError("checkpoint 中缺少训练配置，无法确定模型结构。")

    config = config_from_dict(checkpoint["config"])
    set_seed(config.training.seed)
    test_loader = create_test_loader(
        config.data,
        config.training,
        project_path(config.data.directory),
        pin_memory=device.type == "cuda",
    )
    model = create_model(
        config.model.architecture,
        config.model.num_classes,
        config.model.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    class_correct = [0] * config.model.num_classes
    class_total = [0] * config.model.num_classes

    model.eval()
    with torch.inference_mode():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for label, prediction in zip(labels, predictions, strict=True):
                index = int(label.item())
                class_total[index] += 1
                class_correct[index] += int(prediction.item() == index)

    per_class_accuracy = {
        CIFAR10_CLASSES[index]: class_correct[index] / class_total[index]
        for index in range(config.model.num_classes)
    }
    result: dict[str, object] = {
        "checkpoint": str(resolved_checkpoint),
        "architecture": config.model.architecture,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_accuracy": float(checkpoint["validation_accuracy"]),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "per_class_accuracy": per_class_accuracy,
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if output_path is not None:
        resolved_output = project_path(output_path)
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        resolved_output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"评估结果已保存：{resolved_output}")
    return result


def main() -> None:
    args = create_parser().parse_args()
    run(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
