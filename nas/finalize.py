"""Explicit full-budget retraining and held-out test of one selected run."""

import json
import time
import traceback

import torch
import yaml

from .data import loaders, test_loader
from .experiment import identifier, runtime_environment, write_json
from .models import MODEL_IMPLEMENTATION_VERSION, HybridClassifier
from .medical import digest
from .losses import make_loss, resolve_loss
from .plots import save_confusion, save_curves
from .provenance import search_data_fingerprint, test_data_fingerprint
from .search_space import Genome, SEARCH_SPACE_VERSION
from .training import run_epoch, seed_everything, train


def finalize(run, epochs):
    run = run.resolve()
    experiment = run.parent
    with (run / "run.json").open(encoding="utf-8") as file:
        original = json.load(file)
    if original["status"] != "completed":
        raise ValueError("Only completed search candidates can be finalized")
    with (experiment / "experiment.json").open(encoding="utf-8") as file:
        experiment_state = json.load(file)
    if experiment_state["status"] != "completed":
        raise ValueError("Only candidates from completed experiments can be finalized")
    if experiment_state["search_space_version"] != SEARCH_SPACE_VERSION:
        raise ValueError("Experiment search-space version differs from the current implementation")
    if experiment_state.get("model_implementation_version") != MODEL_IMPLEMENTATION_VERSION:
        raise ValueError("Experiment model implementation differs from the current implementation")
    if experiment_state.get("config_sha256") != digest(experiment / "config.yaml").hex():
        raise ValueError("Experiment configuration is missing its fingerprint or has changed")
    if not experiment_state.get("data_fingerprint"):
        raise ValueError("Experiment does not have a search-data fingerprint")
    with (experiment / "config.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if epochs < int(config["training"]["epochs"]):
        raise ValueError("Finalist epochs must be at least the search budget")
    output = experiment / identifier("final")
    output.mkdir()
    state = {"id": output.name, "source_run": run.name, "status": "running",
             "epochs_budget": epochs, "search_space_version": SEARCH_SPACE_VERSION,
             "model_implementation_version": MODEL_IMPLEMENTATION_VERSION}
    write_json(output / "final.json", state)
    start = time.perf_counter()
    try:
        seed = int(config["training"].get("seed", config["seed"]))
        device = torch.device(config.get("device", "cpu"))
        seed_everything(seed, config.get("deterministic", True))
        state["environment"] = runtime_environment(device)
        if state["environment"] != experiment_state["environment"]:
            raise ValueError("Finalist environment differs from the original experiment")
        train_data, val_data = loaders(config["dataset"], seed)
        if search_data_fingerprint(config["dataset"], train_data, val_data) != experiment_state["data_fingerprint"]:
            raise ValueError("Finalist search data or split differs from the original experiment")
        loss_config = resolve_loss(config["dataset"], config["training"], train_data,
                                   int(config["dataset"]["num_classes"]))
        state["effective_loss"] = loss_config
        model = HybridClassifier(Genome(**original["genome"]),
                                 int(config["dataset"]["num_classes"]),
                                 config.get("model")).to(device)
        seed_everything(seed, config.get("deterministic", True))
        training_config = {**config["training"], "epochs": epochs, "early_stopping_patience": None}
        training_config.pop("early_stopping", None)
        architecture_metadata = {
            "architecture_id": original["architecture_id"],
            "evaluation_id": original["evaluation_id"],
            "search_space_version": SEARCH_SPACE_VERSION,
            "model_implementation_version": MODEL_IMPLEMENTATION_VERSION,
        }
        history, best = train(model, train_data, val_data, training_config, device,
                              output / "checkpoint.pt", loss_config=loss_config,
                              checkpoint_metadata=architecture_metadata)
        write_json(output / "history.json", history)
        # Test data is opened only after the independent full-budget training finishes.
        test = test_loader(config["dataset"], seed)
        test_fingerprint = test_data_fingerprint(config["dataset"], test)
        state["test_data_fingerprint"] = test_fingerprint
        metrics = run_epoch(model, test, device, model.head.out_features,
                            make_loss(loss_config, device))
        if test_data_fingerprint(config["dataset"], test) != test_fingerprint:
            raise ValueError("Held-out test data changed during final evaluation")
        write_json(output / "metrics.json", {"validation": best, "test": metrics})
        save_curves(history, output / "training_curves.png")
        save_confusion(metrics["confusion_matrix"], output / "test_confusion_matrix.png")
        state.update(status="completed", duration_seconds=time.perf_counter() - start)
    except Exception:
        state.update(status="failed", duration_seconds=time.perf_counter() - start,
                     error=traceback.format_exc())
        raise
    finally:
        write_json(output / "final.json", state)
    return output
