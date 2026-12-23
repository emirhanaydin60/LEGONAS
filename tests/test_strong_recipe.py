import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_fixed


torch.set_num_threads(2)


class _SyntheticImages(Dataset):
    def __init__(self, transform):
        self.data = np.random.default_rng(4).integers(
            0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
        self.targets = [0, 1, 0, 1]
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.data[index])), self.targets[index]


def _dataset_cfg():
    return {
        "name": "cifar10",
        "input_size": 224,
        "mean": [0.4914, 0.4822, 0.4465],
        "std": [0.2470, 0.2435, 0.2616],
    }


def test_strong_transform_is_train_only_and_keeps_native_augmentation_order():
    cfg = _dataset_cfg()
    original_train, original_val, original_test = (
        transforms.ToTensor(), transforms.ToTensor(), transforms.ToTensor())
    train_base = _SyntheticImages(original_train)
    val_base = _SyntheticImages(original_val)
    test_base = _SyntheticImages(original_test)
    train_loader = DataLoader(Subset(train_base, range(4)), batch_size=2)

    train_fixed.apply_train_augmentation(train_loader, cfg, "strong_cifar")
    train_steps = train_base.transform.transforms
    assert [type(step) for step in train_steps[:3]] == [
        transforms.RandomCrop, transforms.RandomHorizontalFlip, transforms.TrivialAugmentWide]
    assert isinstance(train_steps[-1], transforms.RandomErasing)
    image = train_base[0][0]
    assert image.shape == (3, 224, 224) and torch.isfinite(image).all()

    forbidden = (transforms.RandomCrop, transforms.TrivialAugmentWide, transforms.RandomErasing)
    for base in (val_base, test_base):
        assert base.transform in (original_val, original_test)
        assert not any(isinstance(step, forbidden) for step in
                       train_fixed.build_train_transform(
                           cfg, augment=False, augmentation="strong_cifar").transforms)
    assert train_fixed.CROP["random_crop_flip"] == (32, 4)
    assert train_fixed.CROP["random_crop_flip_64"] == (64, 8)


def test_batch_mixing_soft_targets_private_rng_and_disabled_path():
    images = torch.arange(4 * 3 * 8 * 8, dtype=torch.float32).reshape(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])
    assert train_fixed.make_batch_mixer(None, 7, 4) is None
    unchanged_images, unchanged_labels = train_fixed.mix_batch(images, labels)
    assert unchanged_images is images and unchanged_labels is labels

    for switch_prob in (0.0, 1.0):
        mixer = train_fixed.make_batch_mixer(
            {"switch_prob": switch_prob}, seed=7, num_classes=4)
        rng_before = torch.random.get_rng_state().clone()
        mixed_images, targets = train_fixed.mix_batch(images, labels, mixer)
        assert mixed_images.shape == images.shape
        assert targets.shape == (4, 4)
        torch.testing.assert_close(targets.sum(dim=1), torch.ones(4))
        assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_soft_target_cross_entropy_matches_hard_ce_and_supports_smoothing_weights():
    logits = torch.tensor([[2.0, -0.5, 0.1], [-0.4, 1.2, 0.2]])
    hard = torch.tensor([0, 1])
    one_hot = F.one_hot(hard, num_classes=3).float()
    cfg = {"label_smoothing": 0.0, "reduction": "mean"}
    loss, _ = train_fixed._soft_target_loss(logits, one_hot, cfg, None)
    torch.testing.assert_close(loss, F.cross_entropy(logits, hard))

    weights = torch.tensor([0.5, 2.0, 1.0])
    weighted_loss, _ = train_fixed._soft_target_loss(logits, one_hot, cfg, weights)
    torch.testing.assert_close(weighted_loss, F.cross_entropy(logits, hard, weight=weights))
    smoothed_loss, _ = train_fixed._soft_target_loss(
        logits, one_hot, {"label_smoothing": 0.1, "reduction": "mean"}, weights)
    assert torch.isfinite(smoothed_loss)


@pytest.mark.parametrize("invalid", [
    None, [], {"unknown": 1}, {"mixup_alpha": 0}, {"cutmix_alpha": -1},
    {"switch_prob": -0.1}, {"switch_prob": 1.1},
])
def test_batch_mix_config_rejects_malformed_values(invalid):
    with pytest.raises(ValueError):
        train_fixed._validate_batch_mix(invalid)


def test_batch_mix_config_defaults_and_strong_protocol_overlay():
    assert train_fixed._validate_batch_mix({}) == {
        "mixup_alpha": 0.2, "cutmix_alpha": 1.0, "switch_prob": 0.5}
    protocol = train_fixed._read_yaml(
        train_fixed.ROOT / "configs" / "v11" / "final_protocol_strong.yaml")
    assert protocol["protocol"]["name"] == "final_strong"
    assert protocol["protocol"]["augmentation"] == "strong_cifar"
    assert protocol["training"]["epochs"] == 200
    assert protocol["training"]["batch_mix"] == {
        "mixup_alpha": 0.2, "cutmix_alpha": 1.0, "switch_prob": 0.5}
    assert protocol["dataset"]["loss"]["label_smoothing"] == 0.1
    base = train_fixed._read_yaml(
        train_fixed.ROOT / "configs" / "v11" / "cifar10_random_seed11.yaml")
    merged = train_fixed._deep_merge(base, {
        key: value for key, value in protocol.items() if key != "protocol"})
    assert merged["dataset"]["loss"]["class_weights"] == base["dataset"]["loss"]["class_weights"]
    assert merged["dataset"]["loss"]["label_smoothing"] == 0.1


def test_strong_recipe_runs_one_synthetic_cpu_training_step():
    cfg = _dataset_cfg()
    dataset = _SyntheticImages(transforms.ToTensor())
    loader = DataLoader(Subset(dataset, [0, 1]), batch_size=2, shuffle=False)
    train_fixed.apply_train_augmentation(loader, cfg, "strong_cifar")
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, kernel_size=1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 2),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    mixer = train_fixed.make_batch_mixer(
        {"mixup_alpha": 0.2, "cutmix_alpha": 1.0, "switch_prob": 0.5}, 11, 2)
    metrics = train_fixed._run_mixed_epoch(
        model, loader, "cpu", 2, loss_fn, optimizer, mixer,
        {"label_smoothing": 0.1, "reduction": "mean"})
    assert sum(map(sum, metrics["confusion_matrix"])) == 2
