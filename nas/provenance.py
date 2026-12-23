"""Fingerprint the actual search data without opening held-out test images."""

import hashlib
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Subset, TensorDataset
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder

from .medical import MedicalDataset, digest


def _update(hash_value, value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    hash_value.update(len(value).to_bytes(8, "big"))
    hash_value.update(value)


def _dataset(hash_value, dataset):
    if isinstance(dataset, TensorDataset):
        _update(hash_value, "tensor")
        for tensor in dataset.tensors:
            array = tensor.detach().cpu().contiguous().numpy()
            _update(hash_value, json.dumps([str(array.dtype), list(array.shape)]))
            _update(hash_value, memoryview(array).cast("B"))
    elif isinstance(dataset, Subset) and isinstance(dataset.dataset, (CIFAR10, CIFAR100)):
        base = dataset.dataset
        name = "cifar100" if isinstance(base, CIFAR100) else "cifar10"
        _update(hash_value, f"{name}-train" if base.train else f"{name}-test")
        _update(hash_value, memoryview(np.ascontiguousarray(base.data)).cast("B"))
        _update(hash_value, np.asarray(base.targets, dtype="<i8").tobytes())
        _update(hash_value, np.asarray(dataset.indices, dtype="<i8").tobytes())
    elif isinstance(dataset, (CIFAR10, CIFAR100)):
        name = "cifar100" if isinstance(dataset, CIFAR100) else "cifar10"
        _update(hash_value, f"{name}-train" if dataset.train else f"{name}-test")
        _update(hash_value, memoryview(np.ascontiguousarray(dataset.data)).cast("B"))
        _update(hash_value, np.asarray(dataset.targets, dtype="<i8").tobytes())
    elif isinstance(dataset, (ImageFolder, MedicalDataset)):
        _update(hash_value, "image-files")
        for path, target in dataset.samples:
            _update(hash_value, str(path))
            _update(hash_value, str(target))
            _update(hash_value, digest(Path(path)))
    else:
        raise TypeError(f"Dataset does not support provenance fingerprinting: {type(dataset).__name__}")


def search_data_fingerprint(config, train_loader, val_loader):
    result = hashlib.sha256()
    _update(result, "nas-search-data-v1")
    if config["name"] in ("medical", "isic2019", "brain_tumor"):
        _update(result, digest(Path(config["manifest"])))
    for label, loader in (("train", train_loader), ("val", val_loader)):
        _update(result, label)
        _dataset(result, loader.dataset)
    return result.hexdigest()


def test_data_fingerprint(config, loader):
    result = hashlib.sha256()
    _update(result, "nas-held-out-test-v1")
    if config["name"] in ("medical", "isic2019", "brain_tumor"):
        _update(result, digest(Path(config["manifest"])))
    _dataset(result, loader.dataset)
    return result.hexdigest()
