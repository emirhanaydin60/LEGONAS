import os
import sys
from argparse import Namespace
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nas import training
from nas.config import resolve_config
from scripts import train_fixed


torch.set_num_threads(2)


class _ImageDataset(Dataset):
    def __init__(self, transform):
        self.images = np.random.default_rng(7).integers(
            0, 256, size=(2, 64, 64, 3), dtype=np.uint8)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index])), index


def _imagefolder_cfg():
    return {"name": "imagefolder", "input_size": 224}


def _base_config(epochs=5):
    return {
        "seed": 3,
        "device": "cpu",
        "deterministic": True,
        "model": {"widths": [16, 16, 16, 16]},
        "dataset": {
            "name": "synthetic", "input_size": 224, "num_classes": 2,
            "batch_size": 2, "train_samples": 2, "val_samples": 2,
        },
        "training": {
            "epochs": epochs, "learning_rate": 0.1, "weight_decay": 0.0001,
            "optimizer": {"name": "sgd", "momentum": 0.9},
            "scheduler": {"name": "none"},
            "early_stopping": {
                "enabled": False, "monitor": "validation_loss", "mode": "min",
                "patience": 8, "min_delta": 0.001,
            },
        },
        "search": {
            "algorithm": "gwo", "population": 3, "iterations": 2,
            "latency_warmup": 1, "latency_repeats": 2,
        },
        "fitness": {
            "weights": {"macro_f1": 0.4, "loss": 0.3, "parameters": 0.2, "flops": 0.1},
            "bounds": {"macro_f1": [0, 1], "loss": [0, 5],
                       "parameters": [0, 10000000], "flops": [0, 2000000000]},
        },
    }


def _write_run_configs(tmp_path, protocol, base=None):
    base_path, protocol_path = tmp_path / "base.yaml", tmp_path / "protocol.yaml"
    base_path.write_text(yaml.safe_dump(base or _base_config(), sort_keys=False), encoding="utf-8")
    protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
    return base_path, protocol_path


def _run_args(tmp_path, base_path, protocol_path, output):
    return Namespace(
        base_config=base_path, protocol_config=protocol_path,
        model="genome:light,residual,residual,residual,residual", seed=3,
        output=output, device="cpu", evaluate_test=False, allow_retest=False,
        test_log=tmp_path / "test_access.jsonl", skip_latency=True,
    )


def test_sbn_train_transform_and_deterministic_eval_center_crop():
    cfg = _imagefolder_cfg()
    image = Image.fromarray(np.random.default_rng(8).integers(
        0, 256, size=(64, 64, 3), dtype=np.uint8))
    train_base = _ImageDataset(train_fixed.build_train_transform(
        cfg, augment=True, augmentation="sbn_tiny_224"))
    assert train_base[0][0].shape == (3, 224, 224)
    train_steps = train_base.transform.transforms
    assert [type(step) for step in train_steps] == [
        transforms.Resize, transforms.RandomCrop, transforms.RandomHorizontalFlip,
        transforms.ToTensor, transforms.Normalize,
    ]
    assert train_steps[0].size == (256, 256)
    assert train_steps[0].interpolation == transforms.InterpolationMode.BILINEAR
    assert train_steps[0].antialias is True
    assert train_steps[1].size == (224, 224)
    assert train_steps[2].p == 0.5

    eval_transform = train_fixed._build_sbn_tiny_transform(cfg, evaluation=True)
    evaluated = eval_transform(image)
    manual = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(image)
    assert evaluated.shape == (3, 224, 224)
    torch.testing.assert_close(evaluated, manual, rtol=0, atol=0)


def test_absent_eval_transform_preserves_validation_and_test_transforms():
    cfg = _imagefolder_cfg()
    original_val, original_test = transforms.ToTensor(), transforms.ToTensor()
    val_loader = DataLoader(_ImageDataset(original_val), batch_size=1)
    test_loader = DataLoader(_ImageDataset(original_test), batch_size=1)
    train_fixed._apply_eval_transform(val_loader, cfg, None)
    train_fixed._apply_eval_transform(test_loader, cfg, None)
    assert val_loader.dataset.transform is original_val
    assert test_loader.dataset.transform is original_test


@pytest.mark.parametrize("augmentation,expected", [
    ("random_crop_flip", [transforms.RandomCrop, transforms.RandomHorizontalFlip,
                          transforms.Resize, transforms.ToTensor, transforms.Normalize]),
    ("random_crop_flip_64", [transforms.RandomCrop, transforms.RandomHorizontalFlip,
                             transforms.Resize, transforms.ToTensor, transforms.Normalize]),
    ("strong_cifar", [transforms.RandomCrop, transforms.RandomHorizontalFlip,
                      transforms.TrivialAugmentWide, transforms.Resize, transforms.ToTensor,
                      transforms.Normalize, transforms.RandomErasing]),
])
def test_existing_train_augmentations_keep_head_transform_steps(augmentation, expected):
    cfg = {"name": "cifar10", "input_size": 224}
    pipeline = train_fixed.build_train_transform(cfg, augment=True, augmentation=augmentation)
    assert [type(step) for step in pipeline.transforms] == expected
    crop_size, crop_padding = train_fixed.CROP[augmentation]
    assert pipeline.transforms[0].size == (crop_size, crop_size)
    assert pipeline.transforms[0].padding == crop_padding
    assert pipeline.transforms[1].p == 0.5


def test_multistep_schedule_uses_strictly_passed_milestones():
    schedule = train_fixed._validate_lr_schedule(
        {"name": "multistep", "milestones": [75, 150, 225]}, 300)
    assert schedule == {"milestones": (75, 150, 225), "gamma": 0.1}
    actual = [
        train_fixed._scheduled_learning_rate(
            0.1, epoch, schedule["milestones"], schedule["gamma"])
        for epoch in (1, 75, 76, 150, 151, 225, 226, 300)
    ]
    assert actual == pytest.approx([0.1, 0.1, 0.01, 0.01, 0.001, 0.001, 0.0001, 0.0001])


def test_lr_schedule_resume_uses_persisted_epoch(tmp_path, monkeypatch):
    base_path, protocol_path = _write_run_configs(tmp_path, {
        "protocol": {
            "name": "resume_test",
            "lr_schedule": {"name": "multistep", "milestones": [2, 4], "gamma": 0.1},
        },
    })
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, kernel_size=1), torch.nn.AdaptiveAvgPool2d(1),
                torch.nn.Flatten())
            self.head = torch.nn.Linear(4, 2)

        def forward(self, inputs):
            return self.head(self.features(inputs))

    monkeypatch.setattr(train_fixed, "_load_model", lambda *_args: TinyModel())
    monkeypatch.setattr(train_fixed, "_measure_cost", lambda *_args: {"synthetic": True})

    original_run_epoch = training.run_epoch
    uninterrupted_lrs = []

    def record_uninterrupted(*args, **kwargs):
        optimizer = kwargs.get("optimizer")
        if optimizer is not None:
            uninterrupted_lrs.append(optimizer.param_groups[0]["lr"])
        return original_run_epoch(*args, **kwargs)

    monkeypatch.setattr(training, "run_epoch", record_uninterrupted)
    uninterrupted_args = _run_args(
        tmp_path, base_path, protocol_path, tmp_path / "uninterrupted")
    train_fixed.run(uninterrupted_args)

    resumed_lrs = []

    def record_resumed(*args, **kwargs):
        optimizer = kwargs.get("optimizer")
        if optimizer is not None:
            resumed_lrs.append(optimizer.param_groups[0]["lr"])
        return original_run_epoch(*args, **kwargs)

    monkeypatch.setattr(training, "run_epoch", record_resumed)
    original_train = training.train
    checkpoint_count = [0]

    def interrupt_after_epoch_two(*args, **kwargs):
        checkpoint = kwargs["on_epoch_checkpoint"]

        def interrupting_checkpoint():
            checkpoint()
            checkpoint_count[0] += 1
            if checkpoint_count[0] == 2:
                raise RuntimeError("interrupted after epoch two")

        kwargs["on_epoch_checkpoint"] = interrupting_checkpoint
        return original_train(*args, **kwargs)

    monkeypatch.setattr(training, "train", interrupt_after_epoch_two)
    resumed_args = _run_args(tmp_path, base_path, protocol_path, tmp_path / "resumed")
    with pytest.raises(RuntimeError, match="interrupted after epoch two"):
        train_fixed.run(resumed_args)
    assert resumed_lrs == [0.1, 0.1]

    monkeypatch.setattr(training, "train", original_train)
    resumed_lrs.clear()
    history, _ = train_fixed.run(resumed_args)
    expected = [0.1, 0.1, 0.01, 0.01, 0.001]
    assert uninterrupted_lrs == pytest.approx(expected)
    assert resumed_lrs == pytest.approx(expected[2:])
    assert len(history) == 5


@pytest.mark.parametrize(("protocol", "base", "message"), [
    ({"protocol": {"eval_transform": "unknown"}}, None, "Unsupported evaluation transform"),
    ({"protocol": {"eval_transform": None}}, None, "Unsupported evaluation transform"),
    ({"protocol": {"lr_schedule": None}}, None, "lr_schedule must be a mapping"),
    ({"protocol": {"augmentation": "sbn_tiny_224"}}, None, "requires the imagefolder dataset"),
    (
        {"protocol": {"lr_schedule": {"name": "multistep", "milestones": [2]}}},
        {**_base_config(), "training": {
            **_base_config()["training"], "scheduler": {"name": "plateau"},
        }},
        "lr_schedule requires training.scheduler none",
    ),
    (
        {"protocol": {"lr_schedule": {"name": "multistep", "milestones": [2, 2]}}},
        None, "milestones",
    ),
    (
        {"protocol": {"lr_schedule": {"name": "multistep", "milestones": [5]}}},
        None, "milestones",
    ),
    (
        {"protocol": {"lr_schedule": {"name": "multistep", "milestones": [2]}}},
        {**_base_config(), "training": {
            **_base_config()["training"], "batch_mix": {},
        }},
        "cannot be combined with training.batch_mix",
    ),
])
def test_protocol_validation_rejects_invalid_sbn_settings(tmp_path, protocol, base, message):
    base_path, protocol_path = _write_run_configs(tmp_path, protocol, base)
    args = _run_args(tmp_path, base_path, protocol_path, tmp_path / "invalid")
    with pytest.raises(ValueError, match=message):
        train_fixed.run(args)


def test_overlay_replaces_changed_optimizer_and_scheduler_blocks():
    base = _base_config()
    base["training"]["scheduler"] = {
        "name": "plateau", "monitor": "validation_loss", "factor": 0.5, "patience": 4,
    }
    overlay = {"training": {
        "optimizer": {"name": "sgd", "momentum": 0.9},
        "scheduler": {"name": "none"},
    }}
    merged = train_fixed._merge_protocol_overlay(base, overlay)
    assert merged["training"]["optimizer"] == {"name": "sgd", "momentum": 0.9}
    assert merged["training"]["scheduler"] == {"name": "none"}


def test_sbn_protocol_resolves_with_macro_f1_and_no_early_stopping():
    base = train_fixed._read_yaml(ROOT / "configs" / "v11" / "tinyimagenet_base.yaml")
    overlay = train_fixed._read_yaml(ROOT / "configs" / "v11" / "final_protocol_sbn_tiny.yaml")
    protocol = overlay.pop("protocol")
    merged = train_fixed._merge_protocol_overlay(base, overlay)
    merged["seed"] = 11
    merged["training"]["seed"] = 11
    resolved = resolve_config(merged)
    assert resolved["training"]["checkpoint_monitor"] == "validation_macro_f1"
    assert resolved["training"]["early_stopping"]["enabled"] is False
    assert resolved["training"]["optimizer"]["name"] == "sgd"
    assert protocol["lr_schedule"]["milestones"] == [75, 150, 225]


def test_eval_transform_requires_transform_capable_loader_dataset():
    with pytest.raises(TypeError, match="must expose a transform"):
        train_fixed._apply_eval_transform(
            Namespace(dataset=object()), _imagefolder_cfg(), "resize256_centercrop224")
