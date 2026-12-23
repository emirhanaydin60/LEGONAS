from copy import deepcopy
from pathlib import Path

import pytest

from nas.config import load_config, resolve_config


def test_examples_resolve_and_defaults_are_persistable():
    for path in Path("configs").glob("*.yaml"):
        raw = load_config(path)
        if "experiments" in raw:   # campaign files list search configs; they are not one
            continue
        resolved = resolve_config(raw)
        assert resolved["schema_version"] == 1
        assert resolved["cache"]["enabled"] is True
        assert resolved["training"]["early_stopping_patience"] is None
        assert resolve_config(resolved) == resolved
        assert "schema_version" not in raw


def test_cifar10_nas_budget_and_cnn_early_stopping_are_separate():
    config = resolve_config(load_config(Path("configs") / "cifar10.yaml"))
    assert config["search"]["population"] == 8
    assert config["search"]["iterations"] == 50
    assert config["search"]["budget"] == 400
    assert config["search"]["early_stopping"] == {
        "enabled": True, "min_iterations": 10, "patience": 6, "min_delta": .001,
    }
    assert config["training"]["early_stopping"] == {
        "enabled": True, "monitor": "validation_loss", "mode": "min",
        "patience": 8, "min_delta": .001,
    }
    assert config["training"]["early_stopping_patience"] is None
    assert config["training"]["epochs"] == 100


def test_cifar10_protocol_settings_match_across_central_configs():
    for name in ("cifar10.yaml", "cifar10_extended_nas.yaml", "cifar10_nas_pilot.yaml"):
        config = resolve_config(load_config(Path("configs") / name))
        assert config["dataset"]["batch_size"] == 32
        assert config["dataset"]["download"] is False
        assert config["dataset"]["loss"]["class_weights"] == {
            "strategy": "effective_number", "beta": .999, "normalization": "mean_one",
        }
        assert config["dataset"]["loss"]["reduction"] == "mean"
        training = config["training"]
        assert training["epochs"] == 100
        assert training["learning_rate"] == .001
        assert training["weight_decay"] == .0001
        assert training["optimizer"]["name"] == "adamw"
        assert training["checkpoint_monitor"] == "validation_loss"
        assert training["early_stopping"] == {
            "enabled": True, "monitor": "validation_loss", "mode": "min",
            "patience": 8, "min_delta": .001,
        }
        assert training["scheduler"] == {
            "name": "plateau", "monitor": "validation_loss", "factor": .5,
            "patience": 4, "threshold": .0001, "min_lr": 0.0,
        }
        assert config["fitness"]["weights"] == {
            "macro_f1": .45, "loss": .35, "parameters": .1, "flops": .1,
        }
        assert config["fitness"]["bounds"]["parameters"] == [0, 10_000_000]
        assert config["fitness"]["bounds"]["flops"] == [0, 2_000_000_000]
        assert 1_261_658 <= config["fitness"]["bounds"]["parameters"][1]
        assert 647_702_026 <= config["fitness"]["bounds"]["flops"][1]


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(mystery=True), "Unknown configuration"),
    (lambda c: c["training"].update(epocs=3), "Unknown training"),
    (lambda c: c["training"].update(epochs=0), "epochs"),
    (lambda c: c["training"].update(checkpoint_monitor="accuracy"), "checkpoint monitor"),
    (lambda c: c["dataset"].update(batch_size=True), "batch_size"),
    (lambda c: c["dataset"].update(horizontal_flip=True), "Unsupported settings"),
    (lambda c: c["dataset"].update(persistent_workers=True), "exact epoch recovery"),
    (lambda c: c["dataset"].update(input_width=32), "input_width"),
    (lambda c: c["training"].update(mixed_precision=True), "requires CUDA"),
    (lambda c: c["training"].update(max_grad_norm=0), "out of range"),
    (lambda c: c["training"].update(validation_frequency=0), "validation_frequency"),
    (lambda c: c["training"].update(early_stopping={"enabled": True, "monitor": "validation_loss",
                                                    "mode": "max"}), "mode conflicts"),
    (lambda c: c["search"].update(crossover_probability=.5), "only supported by nsga2"),
    (lambda c: c["search"].update(
        algorithm="evolution", early_stopping={"enabled": "true"}),
     "enabled must be a boolean"),
    (lambda c: c["search"].update(
        algorithm="evolution", early_stopping={"patience": 0}), "patience"),
    (lambda c: c["search"].update(
        algorithm="evolution", early_stopping={"min_delta": -1}), "out of range"),
    (lambda c: c.setdefault("cache", {}).update(enabled="false"), "boolean"),
    (lambda c: c["fitness"]["weights"].update(loss=-1), "fitness.weights.loss"),
    (lambda c: c["fitness"]["weights"].update(loss=True), "finite number"),
    (lambda c: c["fitness"].update(mode="multiobjective"), "requires fitness.mode"),
    (lambda c: c["fitness"].update(directions={"macro_f1": "minimize"}), "directions"),
])
def test_invalid_configuration_rejected(change, message):
    config = deepcopy(load_config(Path("configs") / "smoke.yaml"))
    change(config)
    with pytest.raises(ValueError, match=message):
        resolve_config(config)


def test_duplicate_yaml_keys_rejected(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("seed: 1\nseed: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(path)


def test_preset_composition_overrides_and_cycle_detection(tmp_path):
    import yaml

    original = load_config(Path("configs") / "smoke.yaml")
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "base.yaml").write_text(
        yaml.safe_dump(original["dataset"]), encoding="utf-8")
    (tmp_path / "datasets" / "extended.yaml").write_text(
        yaml.safe_dump({"preset": "base.yaml", "batch_size": 4}), encoding="utf-8")
    original["dataset"] = {"preset": "datasets/extended.yaml", "batch_size": 6}
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(original), encoding="utf-8")
    config = resolve_config(load_config(path))
    assert config["dataset"]["batch_size"] == 6
    assert config["dataset"]["train_samples"] == 2
    (tmp_path / "datasets" / "base.yaml").write_text("preset: extended.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic"):
        load_config(path)
