"""CIFAR-10 transforms, dataset splitting, and data loaders."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import DataConfig, TrainingConfig

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def create_train_transform(data_config: DataConfig) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_config.mean, data_config.std),
        ]
    )


def create_evaluation_transform(data_config: DataConfig) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(data_config.mean, data_config.std),
        ]
    )


def create_data_loaders(
    data_config: DataConfig,
    training_config: TrainingConfig,
    data_directory: Path,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_transform = create_train_transform(data_config)
    evaluation_transform = create_evaluation_transform(data_config)

    augmented_train_dataset = datasets.CIFAR10(
        root=data_directory, train=True, transform=train_transform, download=True
    )
    evaluation_train_dataset = datasets.CIFAR10(
        root=data_directory, train=True, transform=evaluation_transform, download=False
    )
    test_dataset = datasets.CIFAR10(
        root=data_directory, train=False, transform=evaluation_transform, download=True
    )

    validation_size = data_config.validation_size
    training_size = len(augmented_train_dataset) - validation_size
    permutation = torch.randperm(
        len(augmented_train_dataset),
        generator=torch.Generator().manual_seed(training_config.seed),
    ).tolist()
    train_indices = permutation[:training_size]
    validation_indices = permutation[training_size:]

    train_dataset = Subset(augmented_train_dataset, train_indices)
    validation_dataset = Subset(evaluation_train_dataset, validation_indices)
    common_options = {
        "batch_size": training_config.batch_size,
        "num_workers": data_config.num_workers,
        "pin_memory": pin_memory,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **common_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **common_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **common_options)

    return train_loader, validation_loader, test_loader


def create_test_loader(
    data_config: DataConfig,
    training_config: TrainingConfig,
    data_directory: Path,
    pin_memory: bool = False,
) -> DataLoader:
    """Create only the official test loader for standalone evaluation."""
    test_dataset = datasets.CIFAR10(
        root=data_directory,
        train=False,
        transform=create_evaluation_transform(data_config),
        download=True,
    )
    return DataLoader(
        test_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        pin_memory=pin_memory,
    )
