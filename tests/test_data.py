import torch
import pytest

from nas.data import PartitionCIFAR10, PartitionCIFAR100, loaders, test_loader as make_test_loader
from nas.provenance import search_data_fingerprint


def test_cifar_split_and_held_out_test(monkeypatch, tmp_path):
    calls = []

    class FakeCifar(torch.utils.data.Dataset):
        def __init__(self, root, train, download, transform):
            calls.append(train)
            self.targets = list(range(100)) * 4
            self.transform = transform

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, index):
            return index, self.targets[index]

    monkeypatch.setattr("nas.data.PartitionCIFAR100", FakeCifar)
    config = dict(name="cifar100", root=str(tmp_path), batch_size=4,
                  num_classes=100, validation_fraction=.25)
    train, val = loaders(config, 7)
    assert calls == [True, True]
    assert len(train.dataset) == 300 and len(val.dataset) == 100
    assert not set(train.dataset.indices) & set(val.dataset.indices)
    _, again = loaders(config, 7)
    assert val.dataset.indices == again.dataset.indices
    config["split_seed"] = 99
    _, split_a = loaders(config, 7)
    _, split_b = loaders(config, 8)
    assert split_a.dataset.indices == split_b.dataset.indices
    assert split_a.dataset.indices != val.dataset.indices
    del config["split_seed"]
    config.update(max_train_per_class=2, max_val_per_class=1)
    train_small, val_small = loaders(config, 7)
    assert len(train_small.dataset) == 200 and len(val_small.dataset) == 100
    assert set(train_small.dataset.indices) <= set(train.dataset.indices)
    config["max_train_per_class"] = 0
    with pytest.raises(ValueError, match="max_train_per_class"):
        loaders(config, 7)
    make_test_loader(config, 7)
    assert calls[-1] is False


def test_cifar_checks_only_requested_partition(monkeypatch, tmp_path):
    checked = []
    monkeypatch.setattr("nas.data.check_integrity",
                        lambda path, checksum: checked.append(path) or True)
    dataset = object.__new__(PartitionCIFAR100)
    dataset.root = str(tmp_path)
    dataset.train = True
    assert dataset._check_integrity()
    assert all(path.endswith("train") for path in checked)
    checked.clear()
    dataset.train = False
    assert dataset._check_integrity()
    assert all(path.endswith("test") for path in checked)


def test_synthetic_fingerprints_are_deterministic_and_seed_sensitive():
    config = dict(name="synthetic", num_classes=2, batch_size=2, train_samples=2, val_samples=2)
    train, val = loaders(config, 7)
    first = search_data_fingerprint(config, train, val)
    train, val = loaders(config, 7)
    assert first == search_data_fingerprint(config, train, val)
    train, val = loaders(config, 8)
    assert first != search_data_fingerprint(config, train, val)
    config["input_size"] = 32
    with pytest.raises(ValueError, match="input_size=224"):
        loaders(config, 7)


def test_cifar10_uses_bicubic_and_does_not_open_test_during_search(monkeypatch, tmp_path):
    from torchvision.transforms import InterpolationMode, RandomHorizontalFlip, Resize
    calls = []

    class FakeCifar(torch.utils.data.Dataset):
        def __init__(self, root, train, download, transform):
            calls.append(train)
            self.targets = list(range(10)) * 4
            self.transform = transform

        def __len__(self):
            return len(self.targets)

    monkeypatch.setattr("nas.data.PartitionCIFAR10", FakeCifar)
    config = dict(name="cifar10", root=str(tmp_path), batch_size=4,
                  num_classes=10, validation_fraction=.25,
                  horizontal_flip=True, horizontal_flip_probability=.3)
    train, val = loaders(config, 7)
    assert calls == [True, True]
    assert not set(train.dataset.indices) & set(val.dataset.indices)
    assert len(train.dataset) == 30 and len(val.dataset) == 10
    flips = [transform for transform in train.dataset.dataset.transform.transforms
             if isinstance(transform, RandomHorizontalFlip)]
    assert len(flips) == 1 and flips[0].p == .3
    assert not any(isinstance(transform, RandomHorizontalFlip)
                   for transform in val.dataset.dataset.transform.transforms)
    for data in (train.dataset.dataset, val.dataset.dataset, make_test_loader(config, 7).dataset):
        resize = next(t for t in data.transform.transforms if isinstance(t, Resize))
        assert resize.interpolation == InterpolationMode.BICUBIC
        assert resize.size == (224, 224)
    assert calls == [True, True, False]


def test_cifar10_integrity_does_not_check_test_files(monkeypatch, tmp_path):
    checked = []
    monkeypatch.setattr("nas.data.check_integrity",
                        lambda path, checksum: checked.append(path) or True)
    dataset = object.__new__(PartitionCIFAR10)
    dataset.root = str(tmp_path)
    dataset.train = True
    assert dataset._check_integrity()
    assert len(checked) == 5
    assert all("data_batch_" in path for path in checked)


def test_imagefolder_test_overlap_is_counted(tmp_path):
    from PIL import Image
    colors = {"train": [(1, 2, 3), (4, 5, 6)], "val": [(7, 8, 9)], "test": [(1, 2, 3), (9, 9, 9)]}
    for split, values in colors.items():
        for cls in ("a", "b"):
            folder = tmp_path / split / cls
            folder.mkdir(parents=True)
            for i, color in enumerate(values):
                Image.new("RGB", (8, 8), color).save(folder / f"{i}.png")
    config = dict(name="imagefolder", root=str(tmp_path), batch_size=2, num_classes=2)
    with pytest.raises(ValueError, match="Identical image files"):
        make_test_loader(config, 7)
    loader = make_test_loader(config, 7, allow_train_val_overlap=True)
    assert loader.train_val_overlap == 2 and len(loader.dataset) == 4
