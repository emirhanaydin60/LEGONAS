"""Search-only data loaders. Test partitions are not opened by these functions."""

from pathlib import Path
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from torchvision.datasets.utils import check_integrity

from .medical import medical_datasets
from .preprocessing import resize


class PartitionCIFAR100(datasets.CIFAR100):
    """Verify only the requested partition, without opening test data during search."""

    def _check_integrity(self):
        files = self.train_list if self.train else self.test_list
        return all(check_integrity(str(Path(self.root) / self.base_folder / filename), checksum)
                   for filename, checksum in files)


class PartitionCIFAR10(datasets.CIFAR10):
    """Verify only the requested CIFAR-10 partition."""

    def _check_integrity(self):
        files = self.train_list if self.train else self.test_list
        return all(check_integrity(str(Path(self.root) / self.base_folder / filename), checksum)
                   for filename, checksum in files)


def image_hashes(samples):
    values = set()
    for path, _ in samples:
        with open(path, "rb") as file:
            values.add(hashlib.file_digest(file, "sha256").digest())
    return values


def _loader_options(config):
    workers = config.get("num_workers", 0)
    pin_memory = config.get("pin_memory", False)
    persistent = config.get("persistent_workers", False)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if type(pin_memory) is not bool or type(persistent) is not bool:
        raise ValueError("pin_memory and persistent_workers must be booleans")
    if persistent:
        raise ValueError("persistent_workers is unsupported by exact epoch recovery")
    return {"num_workers": workers, "pin_memory": pin_memory, "persistent_workers": persistent}


def loaders(config, seed):
    if config.get("input_size", 224) != 224:
        raise ValueError("This search-space version requires input_size=224")
    batch = int(config["batch_size"])
    classes = int(config["num_classes"])
    if batch < 1 or classes < 2:
        raise ValueError("batch_size must be positive and num_classes at least 2")
    if config["name"] == "synthetic":
        ntrain, nval = int(config["train_samples"]), int(config["val_samples"])
        if ntrain < 2 or nval < 1:
            raise ValueError("Synthetic training and validation sets are too small")
        generator = torch.Generator().manual_seed(seed)
        train = TensorDataset(torch.rand(ntrain, 3, 224, 224, generator=generator),
                              torch.arange(ntrain) % classes)
        val = TensorDataset(torch.rand(nval, 3, 224, 224, generator=generator),
                            torch.arange(nval) % classes)
    elif config["name"] in ("cifar10", "cifar100"):
        is_cifar10 = config["name"] == "cifar10"
        expected_classes = 10 if is_cifar10 else 100
        if classes != expected_classes:
            raise ValueError(f"{config['name']} requires num_classes={expected_classes}")
        fraction = float(config["validation_fraction"])
        if not 0 < fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")
        mean = config.get("mean", [0.4914, 0.4822, 0.4465] if is_cifar10
                          else [0.5071, 0.4867, 0.4408])
        std = config.get("std", [0.2470, 0.2435, 0.2616] if is_cifar10
                         else [0.2675, 0.2565, 0.2761])
        common = [resize(config), transforms.ToTensor(),
                  transforms.Normalize(mean, std)]
        aug = ([transforms.RandomHorizontalFlip(p=config.get("horizontal_flip_probability", .5))]
               if config.get("horizontal_flip", False) else [])
        root = str(config["root"])
        dataset_class = PartitionCIFAR10 if is_cifar10 else PartitionCIFAR100
        train_data = dataset_class(root, train=True, download=config.get("download", False),
                                   transform=transforms.Compose(aug + common))
        val_data = dataset_class(root, train=True, download=False,
                                 transform=transforms.Compose(common))
        rng = np.random.default_rng(config.get("split_seed", seed))
        targets = np.asarray(train_data.targets)
        train_indices, val_indices = [], []
        limits = {}
        for key in ("max_train_per_class", "max_val_per_class"):
            value = config.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{key} must be a positive integer")
            limits[key] = value
        for cls in range(classes):
            indices = rng.permutation(np.flatnonzero(targets == cls))
            if len(indices) < 2:
                raise ValueError(f"CIFAR class {cls} has fewer than two samples")
            nval = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
            val_indices.extend(indices[:nval][:limits["max_val_per_class"]].tolist())
            train_indices.extend(indices[nval:][:limits["max_train_per_class"]].tolist())
        train, val = Subset(train_data, train_indices), Subset(val_data, val_indices)
    elif config["name"] in ("medical", "isic2019", "brain_tumor"):
        train, val = medical_datasets(config)
    elif config["name"] == "imagefolder":
        root = Path(config["root"])
        mean = config.get("mean", [0.485, 0.456, 0.406])
        std = config.get("std", [0.229, 0.224, 0.225])
        common = [resize(config), transforms.ToTensor(),
                  transforms.Normalize(mean, std)]
        train_transforms = ([transforms.RandomHorizontalFlip(p=config.get("horizontal_flip_probability", .5))]
                            if config.get("horizontal_flip", False) else []) + common
        train = datasets.ImageFolder(root / "train", transform=transforms.Compose(train_transforms))
        val = datasets.ImageFolder(root / "val", transform=transforms.Compose(common))
        if train.class_to_idx != val.class_to_idx or len(train.classes) != classes:
            raise ValueError("Train/validation class mappings or configured class count differ")
        # Identical files across splits are leakage even when their paths differ.
        if image_hashes(train.samples) & image_hashes(val.samples):
            raise ValueError("Identical image files occur in train and validation")
    else:
        raise ValueError(f"Unknown dataset: {config['name']}")
    generator = torch.Generator().manual_seed(seed)
    loader_options = _loader_options(config)
    return (DataLoader(train, batch_size=batch, shuffle=True, generator=generator, **loader_options),
            DataLoader(val, batch_size=batch, shuffle=False, **loader_options))


def test_loader(config, seed, allow_train_val_overlap=False):
    """Open the held-out test partition only during explicit finalist evaluation.

    For image-folder datasets, test images whose file bytes also occur in train or
    validation are counted and exposed as ``loader.train_val_overlap``. They raise unless
    ``allow_train_val_overlap`` is set: an official test split (Tiny-ImageNet val) is kept
    unchanged by decision of 2026-12-01 and the overlap count is reported instead.
    """
    overlap = 0
    if config.get("input_size", 224) != 224:
        raise ValueError("This search-space version requires input_size=224")
    classes, batch = int(config["num_classes"]), int(config["batch_size"])
    name = config["name"]
    if name == "synthetic":
        n = int(config.get("test_samples", config["val_samples"]))
        if n < 1:
            raise ValueError("test_samples must be positive")
        generator = torch.Generator().manual_seed(seed + 1)
        dataset = TensorDataset(torch.rand(n, 3, 224, 224, generator=generator),
                                torch.arange(n) % classes)
    elif name in ("medical", "isic2019", "brain_tumor"):
        _, _, dataset = medical_datasets(config, include_test=True)
    elif name in ("imagefolder", "cifar10", "cifar100"):
        default_mean = {"cifar10": [0.4914, 0.4822, 0.4465],
                        "cifar100": [0.5071, 0.4867, 0.4408]}.get(name, [0.485, 0.456, 0.406])
        default_std = {"cifar10": [0.2470, 0.2435, 0.2616],
                       "cifar100": [0.2675, 0.2565, 0.2761]}.get(name, [0.229, 0.224, 0.225])
        transform = transforms.Compose([resize(config), transforms.ToTensor(),
                                        transforms.Normalize(config.get("mean", default_mean),
                                                             config.get("std", default_std))])
        if name in ("cifar10", "cifar100"):
            expected_classes = 10 if name == "cifar10" else 100
            if classes != expected_classes:
                raise ValueError(f"{name} requires num_classes={expected_classes}")
            dataset_class = PartitionCIFAR10 if name == "cifar10" else PartitionCIFAR100
            dataset = dataset_class(str(config["root"]), train=False, download=False,
                                    transform=transform)
        else:
            root = Path(config["root"])
            dataset = datasets.ImageFolder(root / "test", transform=transform)
            train = datasets.ImageFolder(root / "train")
            val = datasets.ImageFolder(root / "val")
            if train.class_to_idx != val.class_to_idx or train.class_to_idx != dataset.class_to_idx:
                raise ValueError("Train, validation and test class mappings differ")
            if len(train.classes) != classes:
                raise ValueError("Configured class count differs from the dataset")
            seen = image_hashes(train.samples) | image_hashes(val.samples)
            overlap = sum(1 for path, _ in dataset.samples if not image_hashes([(path, 0)]).isdisjoint(seen))
            if overlap and not allow_train_val_overlap:
                raise ValueError("Identical image files occur across test and train/validation")
    else:
        raise ValueError(f"Unknown dataset: {name}")
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, **_loader_options(config))
    loader.train_val_overlap = overlap
    return loader
