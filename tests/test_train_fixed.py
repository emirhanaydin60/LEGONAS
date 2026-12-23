import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import csv
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import select_finalists, train_fixed
from nas import models, training
from nas.search_space import Genome


torch.set_num_threads(2)
GENOME_SPEC = "genome:light,residual,residual,residual,residual"
GENES = ("stem", "stage1", "stage2", "stage3", "stage4")


def _files(tmp_path, *, epochs=1, evaluate_test=False, augmentation="none"):
    base = {
        "seed": 3,
        "device": "cpu",
        "deterministic": True,
        "model": {"widths": [16, 16, 16, 16]},
        "dataset": {
            "name": "synthetic", "input_size": 224, "num_classes": 2,
            "batch_size": 2, "train_samples": 2, "val_samples": 2,
        },
        "training": {
            "epochs": epochs, "learning_rate": 0.001, "weight_decay": 0.0001,
            "optimizer": {"name": "adamw"}, "scheduler": {"name": "none"},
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
    base_path, protocol_path = tmp_path / "base.yaml", tmp_path / "protocol.yaml"
    base_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    protocol = {"protocol": {"name": "test", "evaluate_test": evaluate_test,
                             "augmentation": augmentation}}
    protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
    return base_path, protocol_path


def _args(tmp_path, *, model=GENOME_SPEC, epochs=1, evaluate_test=False,
          output=None, test_log=None, allow_retest=False):
    base, protocol = _files(tmp_path, epochs=epochs, evaluate_test=evaluate_test)
    return Namespace(
        base_config=base, protocol_config=protocol, model=model, seed=3,
        output=output or tmp_path / "output", device="cpu",
        evaluate_test=evaluate_test, allow_retest=allow_retest,
        test_log=test_log or tmp_path / "test_access.jsonl", skip_latency=True,
    )


def _assert_run_files(output, genome=False):
    for filename in ("history.json", "metrics.json", "cost.json", "resolved_config.json", "status.json"):
        assert (output / filename).is_file()
    cost = json.loads((output / "cost.json").read_text(encoding="utf-8"))
    assert cost["flops_flopcounter"] > 0
    assert cost["macs_flopcounter"] == cost["flops_flopcounter"] / 2
    assert cost["latency"]["cpu_threads1_bs1"] is None
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    assert resolved["sha256"]
    assert resolved["sha256"] == hashlib.sha256(
        json.dumps(resolved["config"], sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()
    if genome:
        assert cost["flops_nas"] > 0
        assert cost["macs_nas"] == cost["flops_nas"] / 2
    assert json.loads((output / "status.json").read_text(encoding="utf-8"))["state"] == "completed"


def test_genome_fixed_training_cpu(tmp_path):
    args = _args(tmp_path)
    train_fixed.run(args)
    _assert_run_files(args.output, genome=True)
    assert len(json.loads((args.output / "history.json").read_text(encoding="utf-8"))) == 1


def test_torchvision_fixed_training_cpu(tmp_path):
    args = _args(tmp_path, model="torchvision:mobilenet_v3_small")
    train_fixed.run(args)
    _assert_run_files(args.output)


def test_resume_continues_after_completed_epoch(tmp_path, monkeypatch):
    args = _args(tmp_path, epochs=2)
    original = training.run_epoch
    calls = []

    def fail_on_second_epoch(model, loader, device, classes, loss_fn, optimizer=None, **kwargs):
        calls.append(optimizer is not None)
        if len(calls) == 3:
            raise RuntimeError("interrupted during epoch two")
        return original(model, loader, device, classes, loss_fn, optimizer, **kwargs)

    monkeypatch.setattr(training, "run_epoch", fail_on_second_epoch)
    with pytest.raises(RuntimeError, match="interrupted"):
        train_fixed.run(args)
    assert json.loads((args.output / "status.json").read_text(encoding="utf-8"))["state"] == "failed"
    assert len(calls) == 3

    monkeypatch.setattr(training, "run_epoch", original)
    history, _ = train_fixed.run(args)
    assert len(history) == 2
    assert len(calls) == 3
    assert json.loads((args.output / "status.json").read_text(encoding="utf-8"))["state"] == "completed"


def test_test_once_guard_and_explicit_retest(tmp_path):
    output, test_log = tmp_path / "same-output", tmp_path / "access.jsonl"
    args = _args(tmp_path, evaluate_test=True, output=output, test_log=test_log)
    train_fixed.run(args)
    assert (output / "test_metrics.json").is_file()
    assert "predictions" in json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in test_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1 and records[0]["retest"] is False
    with pytest.raises(SystemExit) as exc:
        train_fixed.run(args)
    assert exc.value.code == 2
    retest_args = _args(tmp_path, evaluate_test=True, output=output, test_log=test_log,
                        allow_retest=True)
    train_fixed.run(retest_args)
    records = [json.loads(line) for line in test_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2 and records[1]["retest"] is True


class _FakeCifar(Dataset):
    def __init__(self, transform):
        self.data = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        self.targets = [0, 1]
        self.train = True
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.fromarray(self.data[index])
        return self.transform(image), self.targets[index]


def test_random_crop_flip_transform_only_replaces_train(tmp_path):
    original_train_transform = transforms.ToTensor()
    validation_transform = transforms.ToTensor()
    train_base = _FakeCifar(original_train_transform)
    val_base = _FakeCifar(validation_transform)
    train_loader = Namespace(dataset=Subset(train_base, [0, 1]))
    val_loader = Namespace(dataset=Subset(val_base, [0, 1]))
    before_val = val_base.transform(Image.fromarray(val_base.data[0])).clone()
    dataset_cfg = {
        "name": "cifar10", "input_size": 224,
        "mean": [0.4914, 0.4822, 0.4465], "std": [0.2470, 0.2435, 0.2616],
        "horizontal_flip": True,
    }
    with pytest.warns(RuntimeWarning, match="replaced"):
        train_fixed.apply_train_augmentation(train_loader, dataset_cfg)
    transform_types = [type(item) for item in train_base.transform.transforms]
    assert transform_types[:2] == [transforms.RandomCrop, transforms.RandomHorizontalFlip]
    assert train_base.transform(Image.fromarray(train_base.data[0])).shape == (3, 224, 224)
    assert val_base.transform is validation_transform
    assert torch.equal(val_base.transform(Image.fromarray(val_base.data[0])), before_val)


def test_flop_counter_reports_macs_for_torchvision_and_genome(tmp_path):
    tiny_model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(), torch.nn.Linear(4, 2),
    )
    tiny_cost = train_fixed._measure_cost(tiny_model, "torchvision:test_tiny", "cpu", True)
    genome = models.HybridClassifier(Genome("light", "residual", "residual", "residual", "residual"),
                                     2, {"widths": [16, 16, 16, 16]})
    genome_cost = train_fixed._measure_cost(genome, GENOME_SPEC, "cpu", True)
    for cost in (tiny_cost, genome_cost):
        assert cost["flops_flopcounter"] > 0
        assert cost["macs_flopcounter"] == cost["flops_flopcounter"] / 2
    assert genome_cost["flops_nas"] > 0
    assert genome_cost["macs_nas"] == genome_cost["flops_nas"] / 2


def _write_candidate(experiments_root, row):
    run_dir = experiments_root / "study" / f"experiment_{row['run_id']}" / row["run_id"]
    run_dir.mkdir(parents=True)
    genome = {key: row[key] for key in GENES}
    (run_dir / "run.json").write_text(json.dumps({"genome": genome}), encoding="utf-8")
    return run_dir


def test_finalist_rules_deduplicate_rank_and_missing_run(tmp_path):
    experiments_root = tmp_path / "experiments"
    candidates = [
        ("A", "0.96", "180000", "4", "run_a"),
        ("A", "0.95", "170000", "3.5", "run_a_duplicate"),
        ("B", "0.94", "90000", "5", "run_b"),
        ("C", "0.91", "150000", "3", "run_c"),
        ("D", "0.90", "220000", "2", "run_d"),
        ("E", "0.86", "350000", "1", "run_e"),
        ("F", "0.84", "400000", "0.5", "run_f"),
    ]
    rows = []
    for name, f1, params, flops, run_id in candidates:
        genome = dict(zip(GENES, (f"stem_{name}", "residual", "residual", "residual", "residual")))
        if run_id == "run_a_duplicate":
            genome = dict(zip(GENES, ("stem_A", "residual", "residual", "residual", "residual")))
        row = {
            "algorithm": "nsga2", **genome, "macro_f1": f1,
            "parameters": params, "flops": flops, "run_id": run_id,
        }
        _write_candidate(experiments_root, row)
        rows.append(row)
    candidates_path = tmp_path / "candidates.csv"
    with candidates_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    result = select_finalists.select(candidates_path, experiments_root)
    chosen = result["chosen"]
    assert [item["run_id"] for item in chosen] == ["run_a", "run_b", "run_c", "run_d", "run_e"]
    assert chosen[2]["skipped_already_chosen"] == ["run_a", "run_a_duplicate", "run_b"]
    assert chosen[2]["rank_within_rule"] == 4
    assert result["rules"] == list(select_finalists.RULES)

    rows[0]["run_id"] = "run_missing"
    with candidates_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="exactly one run directory"):
        select_finalists.select(candidates_path, experiments_root)


def test_crop_size_follows_augmentation_name():
    cfg = {"name": "imagefolder", "input_size": 224}
    crop32 = train_fixed.build_train_transform(cfg, augment=True).transforms[0]
    crop64 = train_fixed.build_train_transform(cfg, augment=True, augmentation="random_crop_flip_64").transforms[0]
    assert (crop32.size, crop32.padding) == ((32, 32), 4)
    assert (crop64.size, crop64.padding) == ((64, 64), 8)


def test_augmentation_applies_to_unwrapped_train_dataset():
    class Plain(Dataset):
        transform = None
        def __len__(self):
            return 1
        def __getitem__(self, index):
            return 0
    loader = torch.utils.data.DataLoader(Plain())
    train_fixed.apply_train_augmentation(loader, {"name": "imagefolder", "input_size": 224}, "random_crop_flip_64")
    assert loader.dataset.transform.transforms[0].size == (64, 64)


def test_save_test_predictions_matches_confusion(tmp_path):
    class WithTargets(Dataset):
        targets = [0, 1, 2, 1]
        def __len__(self):
            return 4
        def __getitem__(self, index):
            return 0
    loader = torch.utils.data.DataLoader(WithTargets(), batch_size=2)
    logits = [torch.tensor([[5., 0, 0], [0, 5., 0]]), torch.tensor([[0, 0, 5.], [5., 0, 0]])]
    cm = [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
    info = train_fixed._save_test_predictions(tmp_path, logits, loader, {"confusion_matrix": cm})
    assert info["saved"] and info["matches_confusion_matrix"] and info["n"] == 4
    stored = np.load(tmp_path / "test_predictions.npz")
    assert stored["predictions"].tolist() == [0, 1, 2, 0] and stored["targets"].tolist() == [0, 1, 2, 1]


def test_save_test_predictions_never_raises(tmp_path):
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.zeros(2, 1)))
    info = train_fixed._save_test_predictions(tmp_path, [torch.zeros(2, 3)], loader, {})
    assert info["saved"] is False and "error" in info
