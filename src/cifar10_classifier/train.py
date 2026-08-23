"""Config-driven training entry point."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import DEFAULT_CONFIG_PATH, AppConfig, load_config, project_path
from .dataset import create_data_loaders
from .model import create_model
from .utils import count_trainable_parameters, get_device, set_seed


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.inference_mode():
        for images, labels in data_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def apply_command_line_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    training = replace(
        config.training,
        epochs=args.epochs if args.epochs is not None else config.training.epochs,
        batch_size=args.batch_size if args.batch_size is not None else config.training.batch_size,
        learning_rate=(
            args.learning_rate
            if args.learning_rate is not None
            else config.training.learning_rate
        ),
    )
    return replace(config, training=training)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 CNN 分类器")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML配置文件路径")
    parser.add_argument("--epochs", type=int, help="覆盖配置中的训练轮数")
    parser.add_argument("--batch-size", type=int, help="覆盖配置中的批量大小")
    parser.add_argument("--learning-rate", type=float, help="覆盖配置中的学习率")
    parser.add_argument("--resume", type=Path, help="从指定checkpoint继续训练")
    parser.add_argument("--check-only", action="store_true", help="只检查配置、数据和模型形状，不执行完整训练")
    return parser


def run(
    config: AppConfig,
    check_only: bool = False,
    resume_path: Path | None = None,
) -> None:
    set_seed(config.training.seed)
    device = get_device()
    data_directory = project_path(config.data.directory)
    model_path = project_path(config.output.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader, validation_loader, test_loader = create_data_loaders(
        config.data, config.training, data_directory, pin_memory=device.type == "cuda"
    )
    model = create_model(
        architecture=config.model.architecture,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout,
    ).to(device)

    print(f"设备：{device}")
    print(f"数据目录：{data_directory}")
    print(f"训练/验证/测试：{len(train_loader.dataset)}/{len(validation_loader.dataset)}/{len(test_loader.dataset)}")
    print(f"参数量：{count_trainable_parameters(model):,}")
    print(f"配置：epochs={config.training.epochs}, batch_size={config.training.batch_size}, learning_rate={config.training.learning_rate}")

    if check_only:
        images, labels = next(iter(train_loader))
        with torch.inference_mode():
            logits = model(images.to(device))
        expected_shape = (images.size(0), config.model.num_classes)
        if tuple(logits.shape) != expected_shape:
            raise RuntimeError(f"模型输出形状错误：得到 {tuple(logits.shape)}，期望 {expected_shape}")
        print(f"检查通过：images={tuple(images.shape)}, labels={tuple(labels.shape)}, logits={tuple(logits.shape)}")
        return

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(config.training.lr_milestones),
        gamma=config.training.lr_gamma,
    )
    start_epoch = 1
    best_validation_accuracy = 0.0

    if resume_path is not None:
        resolved_resume_path = project_path(resume_path)
        checkpoint = torch.load(
            resolved_resume_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_validation_accuracy = float(checkpoint["validation_accuracy"])
        print(f"已恢复checkpoint：{resolved_resume_path}")
        print(f"继续训练起始轮次：{start_epoch}")

    for epoch in range(start_epoch, config.training.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation_loss, validation_accuracy = evaluate(model, validation_loader, criterion, device)
        current_learning_rate = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:02d}/{config.training.epochs}] "
            f"学习率={current_learning_rate:.6f} "
            f"训练损失={train_loss:.4f} 训练准确率={train_accuracy:.2%} "
            f"验证损失={validation_loss:.4f} 验证准确率={validation_accuracy:.2%}"
        )
        scheduler.step()

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": validation_accuracy,
                    "config": asdict(config),
                },
                model_path,
            )
            print(f"  已保存最佳模型：{model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print(f"最佳验证准确率：{best_validation_accuracy:.2%}")
    print(f"测试损失：{test_loss:.4f}")
    print(f"测试准确率：{test_accuracy:.2%}")


def main() -> None:
    args = create_parser().parse_args()
    config = apply_command_line_overrides(load_config(args.config), args)
    run(config, check_only=args.check_only, resume_path=args.resume)


if __name__ == "__main__":
    main()
