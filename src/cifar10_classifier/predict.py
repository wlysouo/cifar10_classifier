"""Predict the CIFAR-10 class of a single image."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .config import config_from_dict, project_path
from .dataset import CIFAR10_CLASSES
from .model import create_model
from .utils import get_device


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="使用 checkpoint 预测单张图片")
    parser.add_argument("image", type=Path, help="待预测图片路径")
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint 路径")
    parser.add_argument("--top-k", type=int, default=3, help="显示概率最高的类别数")
    return parser


def run(image_path: Path, checkpoint_path: Path, top_k: int = 3) -> list[tuple[str, float]]:
    if not 1 <= top_k <= len(CIFAR10_CLASSES):
        raise ValueError(f"top_k 必须在 1 到 {len(CIFAR10_CLASSES)} 之间。")

    device = get_device()
    resolved_checkpoint = project_path(checkpoint_path)
    checkpoint = torch.load(resolved_checkpoint, map_location=device, weights_only=True)
    if "config" not in checkpoint:
        raise ValueError("checkpoint 中缺少训练配置，无法确定模型结构。")
    config = config_from_dict(checkpoint["config"])

    model = create_model(
        config.model.architecture,
        config.model.num_classes,
        config.model.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(config.data.mean, config.data.std),
        ]
    )
    resolved_image = image_path.expanduser().resolve()
    with Image.open(resolved_image) as image:
        image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]
    values, indices = probabilities.topk(top_k)
    predictions = [
        (CIFAR10_CLASSES[int(index)], float(value))
        for value, index in zip(values.cpu(), indices.cpu(), strict=True)
    ]

    print(f"图片：{resolved_image}")
    for rank, (class_name, probability) in enumerate(predictions, start=1):
        print(f"{rank}. {class_name:<10} {probability:.2%}")
    return predictions


def main() -> None:
    args = create_parser().parse_args()
    run(args.image, args.checkpoint, args.top_k)


if __name__ == "__main__":
    main()
