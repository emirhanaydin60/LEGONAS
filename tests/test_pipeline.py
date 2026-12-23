import pytest
import torch
from torch import nn
from PIL import Image

from nas.data import loaders
from nas.evaluation import classification_metrics, model_cost, latency
from nas.models import HybridClassifier
from nas.search_space import Genome, STAGE_CHOICES, STEM_CHOICES
from nas.training import seed_everything, train


def test_cost_and_metrics():
    model = nn.Sequential(nn.Conv2d(3, 2, 3, bias=False), nn.Flatten(), nn.Linear(50, 2))
    cost = model_cost(model, (1, 3, 7, 7))
    assert cost["flops"] == 2 * (2 * 5 * 5 * 3 * 3 * 3 + 50 * 2) + 2
    assert cost["parameters"] == sum(p.numel() for p in model.parameters())
    metrics = classification_metrics(torch.tensor([[2, 1], [1, 2]]))
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx(2 / 3)
    assert classification_metrics(torch.tensor([[2, 0], [0, 0]]))["balanced_accuracy"] == 1
    timing = latency(model, (1, 3, 7, 7), warmup=0, repeats=3)
    assert timing["milliseconds_per_batch"] > 0
    assert timing["standard_deviation_milliseconds_per_batch"] >= 0
    assert timing["repeats"] == 3


def test_reject_duplicate_files_across_splits(tmp_path):
    for split in ("train", "val"):
        for cls in ("a", "b"):
            directory = tmp_path / split / cls
            directory.mkdir(parents=True)
            Image.new("RGB", (4, 4), "red").save(directory / "a.png")
    config = dict(name="imagefolder", root=str(tmp_path), batch_size=2, num_classes=2)
    with pytest.raises(ValueError, match="Identical"):
        loaders(config, 0)


def test_real_training_checkpoint(tmp_path):
    seed_everything(4)
    config = dict(name="synthetic", batch_size=2, num_classes=2, train_samples=2, val_samples=2)
    train_loader, val_loader = loaders(config, 4)
    model = HybridClassifier(Genome.decode([0] * 5), 2)
    history, best = train(model, train_loader, val_loader,
                          dict(epochs=1, learning_rate=.001), "cpu", tmp_path / "best.pt")
    assert len(history) == 1
    assert 0 <= best["macro_f1"] <= 1
    checkpoint = torch.load(tmp_path / "best.pt", weights_only=True)
    assert checkpoint["epoch"] == 1 and "optimizer" in checkpoint
    cost = model_cost(model)
    assert sum(c["flops"] for c in cost["components"].values()) == cost["flops"]
    assert sum(c["parameters"] for c in cost["components"].values()) == cost["parameters"]


def test_nonconvolution_operations_and_unknown_operator():
    class Arithmetic(nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(torch.relu(x + x) * x, 1)

    cost = model_cost(Arithmetic(), (1, 1, 2, 2))
    assert cost["flops"] == 4 + 4 + 4
    assert cost["non_flop_scalar_ops"] == 4

    class Unknown(Arithmetic):
        def forward(self, x):
            return torch.exp(x)

    with pytest.raises(ValueError, match="Unsupported operator"):
        model_cost(Unknown(), (1, 1, 2, 2))


def test_cost_includes_bias_normalization_and_pooling():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4),
                          nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16, 2))
    cost = model_cost(model, (1, 3, 4, 4))
    assert cost["flops"] == (2 * 64 * 27 + 64) + (2 * 64) + (16 * 4) + (2 * 2 * 16 + 2)
    assert cost["non_flop_scalar_ops"] == 64


@pytest.mark.parametrize("kind", STAGE_CHOICES)
def test_cost_supports_every_block_family(kind):
    genome = Genome("light", kind, "residual", "residual", "residual")
    cost = model_cost(HybridClassifier(genome, 2))
    assert cost["flops"] > 0
    assert cost["non_flop_scalar_ops"] > 0
    assert sum(c["flops"] for c in cost["components"].values()) == cost["flops"]
    assert cost["training_parameters"] == cost["parameters"]
    assert cost["inference_parameters"] <= cost["training_parameters"]
    assert cost["flops_model_version"] == "3"


@pytest.mark.parametrize("kind", STEM_CHOICES)
def test_cost_supports_every_stem_family(kind):
    genome = Genome(kind, "residual", "residual", "residual", "residual")
    cost = model_cost(HybridClassifier(genome, 2))
    assert cost["flops"] > 0
    assert cost["parameters"] > 0


def test_early_stopping(tmp_path, monkeypatch):
    model = HybridClassifier(Genome.decode([0] * 5), 2)

    def constant_epoch(*args, **kwargs):
        return {"macro_f1": .5, "loss": 1.0}

    monkeypatch.setattr("nas.training.run_epoch", constant_epoch)
    history, _ = train(model, None, None,
                       dict(epochs=5, learning_rate=.001, early_stopping_patience=1),
                       "cpu", tmp_path / "best.pt")
    assert len(history) == 2


def test_early_stopping_uses_min_delta(tmp_path, monkeypatch):
    from nas import training

    calls = 0
    validation_scores = iter((.5, .5005, .5006, .502))

    def measured_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls % 2:
            return {"macro_f1": .5, "loss": 1.0}
        return {"macro_f1": next(validation_scores), "loss": 1.0}

    monkeypatch.setattr(training, "run_epoch", measured_epoch)
    history, _ = train(
        HybridClassifier(Genome.decode([0] * 5), 2), None, None,
        {"epochs": 5, "learning_rate": .001,
         "early_stopping": {"enabled": True, "monitor": "validation_macro_f1",
                            "mode": "max", "patience": 2, "min_delta": .001}},
        "cpu", tmp_path / "best.pt")
    assert len(history) == 3


@pytest.mark.parametrize("workers", [0, 1])
def test_training_recovery_restores_model_optimizer_and_rng(tmp_path, monkeypatch, caplog, workers):
    from torch.utils.data import DataLoader, TensorDataset
    import nas.training as training

    class SmallModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(.3)
            self.head = nn.Linear(3, 2)

        def forward(self, x):
            return self.head(self.dropout(x))

    data = TensorDataset(torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18,
                         torch.tensor([0, 1, 0, 1, 0, 1]))
    config = dict(epochs=3, learning_rate=.001,
                  optimizer={"name": "sgd", "momentum": .9},
                  scheduler={"name": "plateau", "monitor": "validation_loss", "patience": 0})

    def setup():
        seed_everything(42)
        model = SmallModel()
        train_data = DataLoader(data, batch_size=2, shuffle=True,
                                generator=torch.Generator().manual_seed(7), num_workers=workers)
        val_data = DataLoader(data, batch_size=2, num_workers=workers)
        return model, train_data, val_data

    full_model, train_data, val_data = setup()
    full_history, full_best = train(full_model, train_data, val_data, config, "cpu",
                                    tmp_path / "full.pt")
    interrupted, train_data, val_data = setup()
    real_epoch = training.run_epoch
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("interruption")
        return real_epoch(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(training, "run_epoch", interrupt)
        with pytest.raises(RuntimeError, match="interruption"):
            train(interrupted, train_data, val_data, config, "cpu", tmp_path / "interrupted.pt",
                  recovery_path=tmp_path / "latest.pt", recovery_identity="evaluation")
    resumed, train_data, val_data = setup()
    seed_everything(999)
    resumed_history, resumed_best = train(resumed, train_data, val_data, config, "cpu",
                                          tmp_path / "resumed.pt", recovery_path=tmp_path / "latest.pt",
                                          recovery_identity="evaluation")
    assert resumed_history == full_history
    assert resumed_best == full_best
    for expected, actual in zip(full_model.parameters(), resumed.parameters()):
        assert torch.equal(expected, actual)
    (tmp_path / "latest.pt").write_bytes(b"corrupt")
    recovered, train_data, val_data = setup()
    recovered_history, _ = train(recovered, train_data, val_data, config, "cpu",
                                 tmp_path / "recovered.pt", recovery_path=tmp_path / "latest.pt",
                                 recovery_identity="evaluation")
    assert recovered_history == full_history
    assert "checking backup" in caplog.text
    for expected, actual in zip(full_model.parameters(), recovered.parameters()):
        assert torch.equal(expected, actual)
    with pytest.raises(ValueError, match="identity mismatch"):
        train(resumed, train_data, val_data, config, "cpu", tmp_path / "bad.pt",
              recovery_path=tmp_path / "latest.pt", recovery_identity="different")


def test_plateau_scheduler_uses_validation_loss_and_configured_patience(
        tmp_path, monkeypatch, caplog):
    import logging

    model = HybridClassifier(Genome.decode([0] * 5), 2)
    monkeypatch.setattr("nas.training.run_epoch", lambda *args, **kwargs: {"macro_f1": .5, "loss": 1.0})
    with caplog.at_level(logging.INFO, logger="nas.training"):
        history, _ = train(model, None, None,
                           {"epochs": 7, "learning_rate": .01,
                            "checkpoint_monitor": "validation_loss",
                            "scheduler": {"name": "plateau", "patience": 4, "factor": .5}},
                           "cpu", tmp_path / "best.pt")
    assert [entry["learning_rate"] for entry in history] == pytest.approx(
        [.01] * 6 + [.005])
    assert "Scheduler changed learning rate" in caplog.text
    assert "best_validation_loss=1" in caplog.text
    assert "checkpoint_epoch=1" in caplog.text


def test_validation_loss_selects_checkpoint_and_logs_monitor(tmp_path, monkeypatch, caplog):
    import logging
    import nas.training as training

    measured = iter((
        {"macro_f1": .5, "loss": 1.0},
        {"macro_f1": .9, "loss": .9},
        {"macro_f1": .5, "loss": 1.0},
        {"macro_f1": .5, "loss": .5},
        {"macro_f1": .5, "loss": 1.0},
        {"macro_f1": 1.0, "loss": .7},
    ))
    monkeypatch.setattr(training, "run_epoch", lambda *args, **kwargs: next(measured))
    config = {
        "epochs": 3, "learning_rate": .001,
        "checkpoint_monitor": "validation_loss",
        "early_stopping": {"enabled": False, "monitor": "validation_loss",
                           "mode": "min", "patience": 8, "min_delta": .001},
    }
    with caplog.at_level(logging.INFO, logger="nas.training"):
        history, best = train(
            HybridClassifier(Genome.decode([0] * 5), 2), None, None,
            config, "cpu", tmp_path / "best.pt")
    checkpoint = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    assert len(history) == 3
    assert best["loss"] == pytest.approx(.5)
    assert best["macro_f1"] == pytest.approx(.5)
    assert checkpoint["epoch"] == 2
    assert checkpoint["checkpoint_monitor"] == "validation_loss"
    assert checkpoint["checkpoint_value"] == pytest.approx(.5)
    assert "Checkpoint updated at epoch 2" in caplog.text
    assert "checkpoint_epoch=2" in caplog.text
    assert "best_validation_loss=0.5" in caplog.text


def test_plateau_scheduler_state_survives_recovery(tmp_path, monkeypatch):
    import nas.training as training

    config = {"epochs": 4, "learning_rate": .01,
              "scheduler": {"name": "plateau", "patience": 0, "factor": .5}}
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("interrupted")
        return {"macro_f1": .5, "loss": 1.0}

    monkeypatch.setattr(training, "run_epoch", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        train(HybridClassifier(Genome.decode([0] * 5), 2), None, None, config, "cpu",
              tmp_path / "best.pt", recovery_path=tmp_path / "latest.pt", recovery_identity="id")
    monkeypatch.setattr(training, "run_epoch", lambda *args, **kwargs: {"macro_f1": .5, "loss": 1.0})
    history, _ = train(HybridClassifier(Genome.decode([0] * 5), 2), None, None, config, "cpu",
                       tmp_path / "best.pt", recovery_path=tmp_path / "latest.pt",
                       recovery_identity="id")
    assert [entry["learning_rate"] for entry in history] == pytest.approx([.01, .01, .005, .0025])


def test_gradient_clipping_limits_parameter_step():
    from torch.utils.data import DataLoader, TensorDataset
    from nas.training import run_epoch

    model = nn.Linear(1, 2, bias=False)
    nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    loader = DataLoader(TensorDataset(torch.tensor([[100.]]), torch.tensor([0])))
    run_epoch(model, loader, "cpu", 2, nn.CrossEntropyLoss(), optimizer, max_grad_norm=.1)
    assert model.weight.detach().norm().item() == pytest.approx(.1, rel=1e-5)


def test_deterministic_setting_is_applied():
    try:
        seed_everything(1, deterministic=False)
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        seed_everything(1)
    assert torch.are_deterministic_algorithms_enabled()


def test_validation_frequency_and_loss_based_early_stopping(tmp_path, monkeypatch):
    model = HybridClassifier(Genome.decode([0] * 5), 2)
    monkeypatch.setattr("nas.training.run_epoch", lambda *args, **kwargs: {"macro_f1": .5, "loss": 1.0})
    config = {"epochs": 8, "learning_rate": .001, "validation_frequency": 2,
              "early_stopping": {"enabled": True, "monitor": "validation_loss",
                                 "mode": "min", "patience": 1}}
    history, best = train(model, None, None, config, "cpu", tmp_path / "best.pt")
    assert len(history) == 4
    assert [row["validation"] is not None for row in history] == [False, True, False, True]
    assert best["macro_f1"] == .5


def test_recovery_before_first_validation(tmp_path, monkeypatch):
    import nas.training as training

    config = {"epochs": 3, "learning_rate": .001, "validation_frequency": 2}
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupt before validation")
        return {"macro_f1": .5, "loss": 1.0}

    monkeypatch.setattr(training, "run_epoch", interrupt)
    with pytest.raises(RuntimeError, match="before validation"):
        train(HybridClassifier(Genome.decode([0] * 5), 2), None, None, config, "cpu",
              tmp_path / "best.pt", recovery_path=tmp_path / "latest.pt", recovery_identity="id")
    assert training.load_training_recovery(tmp_path / "latest.pt")["best_checkpoint"] is None
    monkeypatch.setattr(training, "run_epoch", lambda *args, **kwargs: {"macro_f1": .5, "loss": 1.0})
    history, _ = train(HybridClassifier(Genome.decode([0] * 5), 2), None, None, config, "cpu",
                       tmp_path / "best.pt", recovery_path=tmp_path / "latest.pt", recovery_identity="id")
    assert [row["validation"] is not None for row in history] == [False, True, True]


def test_epoch_snapshot_retention(tmp_path, monkeypatch):
    monkeypatch.setattr("nas.training.run_epoch", lambda *args, **kwargs: {"macro_f1": .5, "loss": 1.0})
    train(HybridClassifier(Genome.decode([0] * 5), 2), None, None,
          {"epochs": 4, "learning_rate": .001}, "cpu", tmp_path / "best.pt",
          recovery_path=tmp_path / "latest.pt", recovery_identity="id",
          checkpoint_options={"retention": 4, "archive_every_epochs": 1})
    snapshots = sorted(tmp_path.glob("latest.pt.snapshot-*"))
    assert len(snapshots) == 2
    assert [int(path.name.split("-")[-1]) for path in snapshots] == [3, 4]
    assert (tmp_path / "latest.pt").is_file() and (tmp_path / "latest.pt.bak").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_amp_scaler_and_rng_resume_on_cuda(tmp_path, monkeypatch):
    from torch.utils.data import DataLoader, TensorDataset
    import nas.training as training

    class SmallModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(.2)
            self.head = nn.Linear(3, 2)

        def forward(self, x):
            return self.head(self.dropout(x))

    dataset = TensorDataset(torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18,
                            torch.tensor([0, 1, 0, 1, 0, 1]))
    config = {"epochs": 2, "learning_rate": .001, "mixed_precision": True, "max_grad_norm": .5}

    def setup():
        seed_everything(17)
        return (SmallModel().cuda(),
                DataLoader(dataset, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(7)),
                DataLoader(dataset, batch_size=2))

    full, train_data, val_data = setup()
    full_history, _ = train(full, train_data, val_data, config, "cuda", tmp_path / "full.pt")
    interrupted, train_data, val_data = setup()
    real_epoch = training.run_epoch
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("interrupt CUDA training")
        return real_epoch(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(training, "run_epoch", fail)
        with pytest.raises(RuntimeError, match="interrupt CUDA"):
            train(interrupted, train_data, val_data, config, "cuda", tmp_path / "part.pt",
                  recovery_path=tmp_path / "latest.pt", recovery_identity="amp")
    progress = training.load_training_recovery(tmp_path / "latest.pt")
    assert progress["scaler"]["scale"] > 0
    resumed, train_data, val_data = setup()
    history, _ = train(resumed, train_data, val_data, config, "cuda", tmp_path / "resumed.pt",
                       recovery_path=tmp_path / "latest.pt", recovery_identity="amp")
    assert history == full_history
    for expected, actual in zip(full.parameters(), resumed.parameters()):
        assert torch.equal(expected, actual)
