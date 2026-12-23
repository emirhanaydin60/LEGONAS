"""Run an auditable search without opening a test partition."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import copy
import csv
import json
import logging
import math
import os
import pickle
import platform
import shutil
import time
import traceback
import zipfile
from uuid import uuid4

import torch
import numpy
import torchvision
import yaml
import matplotlib
import PIL

from .data import loaders
from .cache import (EvaluationCache, _atomic_json, _key_lock, backup_file, file_hash,
                    fingerprint as hash_value, identities)
from .checkpoint import archive_snapshot
from .config import resolve_config
from .evaluation import latency, model_cost
from .flops import FLOP_MODEL_VERSION
from .models import (
    MODEL_IMPLEMENTATION_VERSION, HybridClassifier, decode_architecture, validate_model,
)
from .medical import digest
from .losses import resolve_loss
from .optimization import evolution, gwo, pso, random_search, nsga2
from .optimization.fitness import (
    evolution_fitness_components, evolution_fitness_protocol, objectives, pareto_indices,
    weighted_fitness,
)
from .optimization.common import Evaluation
from .optimization.early_stopping import advance_state, initial_state
from .optimization.pareto import front_quality
from .plots import save_confusion, save_curves
from .provenance import search_data_fingerprint
from .search_space import Genome, SEARCH_SPACE_VERSION, resolve_choices, validate_genome
from .training import load_training_recovery, seed_everything, train

LOG = logging.getLogger(__name__)

CANDIDATE_EVALUATION_PROTOCOL = 6


def write_json(path, data):
    _atomic_json(path, data)


def identifier(prefix):
    return f"{prefix}_{uuid4().hex}"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def evaluation_source_hashes(package_root):
    root = Path(package_root)
    return {path.relative_to(root).as_posix(): file_hash(path)
            for path in sorted(root.rglob("*.py"))}


def evaluation_dataset_config(dataset):
    ignored = set()
    if dataset["name"] == "synthetic":
        ignored.add("test_samples")
    elif dataset["name"] in ("cifar10", "cifar100"):
        ignored.update(("root", "download"))
    return {key: value for key, value in dataset.items() if key not in ignored}


def update_study_readme(study, study_state):
    lines = [f"# {study_state['id']}", "", f"Status: {study_state['status']}", "",
             "| Experiment | Algorithm | Status | Best validation macro-F1 |",
             "| --- | --- | --- | ---: |"]
    for path in sorted(study.glob("experiment_*")):
        if not path.is_dir():
            continue
        with (path / "experiment.json").open(encoding="utf-8") as file:
            experiment = json.load(file)
        summary_path = path / "summary.json"
        best = "-"
        if summary_path.is_file():
            with summary_path.open(encoding="utf-8") as file:
                best = f"{json.load(file)['best_macro_f1']:.6f}"
        lines.append(f"| [{path.name}]({path.name}/experiment.json) | "
                     f"{experiment['algorithm']} | {experiment['status']} | {best} |")
    (study / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def runtime_environment(device):
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": numpy.__version__,
            "pyyaml": yaml.__version__, "pillow": PIL.__version__,
            "matplotlib": matplotlib.__version__, "platform": platform.platform(),
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda"
            else platform.processor()}


def run_search(config, results_root, study_path=None, resume_path=None):
    config = copy.deepcopy(config)
    checkpoint = config.get("checkpoint", {})
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a mapping")
    mode = checkpoint.pop("mode", "new")
    target = checkpoint.pop("experiment_path", None)
    restart_of = None
    if mode not in ("new", "resume", "restart"):
        raise ValueError("checkpoint.mode must be new, resume or restart")
    if target is not None and (not isinstance(target, (str, Path)) or not str(target)):
        raise ValueError("checkpoint.experiment_path must be a nonempty path")
    if mode == "new" and target is not None:
        raise ValueError("checkpoint.experiment_path requires resume or restart")
    if mode == "resume":
        if target is None and resume_path is None:
            raise ValueError("Resume requires checkpoint.experiment_path")
        if target is not None and resume_path is not None and Path(target).resolve() != Path(resume_path).resolve():
            raise ValueError("Conflicting resume paths")
        resume_path = target if target is not None else resume_path
    if mode == "restart":
        if target is None or resume_path is not None or study_path is not None:
            raise ValueError("Restart requires checkpoint.experiment_path and no study or resume path")
        restart_of = Path(target).resolve()
        with (restart_of / "experiment.json").open(encoding="utf-8") as file:
            original_state = json.load(file)
        if original_state.get("config_sha256") != digest(restart_of / "config.yaml").hex():
            raise ValueError("Restart source configuration has changed")
        with (restart_of / "config.yaml").open(encoding="utf-8") as file:
            original_config = yaml.safe_load(file)
        if resolve_config(config) != original_config:
            raise ValueError("Restart configuration differs from the original experiment")
        experiment_options = config.setdefault("experiment", {})
        experiment_options.pop("study_id", None)
        experiment_options.pop("experiment_id", None)
    config = resolve_config(config)
    if resume_path is not None and not config["deterministic"]:
        raise ValueError("Exact search resume requires deterministic algorithms")
    try:
        requested_device = torch.device(config["device"])
    except RuntimeError as exc:
        raise ValueError(f"Invalid device: {config['device']}") from exc
    if requested_device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA devices are supported")
    if requested_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if requested_device.index is not None and requested_device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {requested_device.index}")
    algorithm = config["search"]["algorithm"]
    nas_early_stopping = algorithm in (
        "evolution", "regularized_evolution", "nsga2")
    if nas_early_stopping:
        early_stopping_options = config["search"]["early_stopping"]
        early_stopping_metric = (
            "hypervolume" if algorithm == "nsga2" else "fitness")
        hypervolume_reference = list(config["fitness"]["pareto_reference"])
        early_stopping_config = {
            "enabled": early_stopping_options["enabled"],
            "min_iterations": early_stopping_options["min_iterations"],
            "patience": early_stopping_options["patience"],
            "min_delta": early_stopping_options["min_delta"],
            "max_iterations": config["search"]["iterations"],
            "population_size": config["search"]["population"],
            "metric": early_stopping_metric,
            "hypervolume_reference_point": hypervolume_reference,
        }
    else:
        early_stopping_config = None
    if resume_path is not None and study_path is not None:
        raise ValueError("Cannot specify both study_path and resume_path")
    if resume_path is not None:
        experiment = Path(resume_path).resolve()
        study = experiment.parent
        if not (experiment / "experiment.json").is_file():
            raise ValueError("Resume path is not an existing experiment")
    elif study_path is None:
        study_id = config["experiment"].get("study_id")
        study = Path(results_root) / (f"study_{study_id}" if study_id else identifier("study"))
        study.mkdir(parents=True, exist_ok=False)
        study_state = {"id": study.name, "status": "planned", "created_at": timestamp()}
        write_json(study / "study.json", study_state)
    else:
        study = Path(study_path)
        if config["experiment"].get("study_id") and study.name != f"study_{config['experiment']['study_id']}":
            raise ValueError("Configured study_id does not match study path")
    with _key_lock(study / ".search.lock", 1):
        return _run_locked(config, results_root, study, algorithm, resume_path, restart_of,
                           nas_early_stopping, early_stopping_config,
                           hypervolume_reference if nas_early_stopping else
                           list(config["fitness"]["pareto_reference"]))


def _run_locked(config, results_root, study, algorithm, resume_path, restart_of,
                nas_early_stopping, early_stopping_config, hypervolume_reference):
    with (study / "study.json").open(encoding="utf-8") as file:
        study_state = json.load(file)
    if study_state["id"] != study.name:
        raise ValueError("Study ID does not match the study directory")
    if resume_path is not None:
        experiment = Path(resume_path).resolve()
        with (experiment / "experiment.json").open(encoding="utf-8") as file:
            state = json.load(file)
        if state["id"] != experiment.name or state["study_id"] != study.name:
            raise ValueError("Experiment identity does not match the directory")
        if state["status"] not in ("running", "failed", "interrupted"):
            raise ValueError("Only interrupted or failed experiments can be resumed")
        if state["algorithm"] != algorithm:
            raise ValueError("Resume algorithm differs from original")
        config_path = experiment / "config.yaml"
        pristine = (not (experiment / "search_checkpoint.json").exists()
                    and not (experiment / "search_checkpoint.json.bak").exists()
                    and not any(experiment.glob("run_*")))
        if not config_path.exists() and pristine and not state.get("config_sha256"):
            with config_path.open("w", encoding="utf-8") as file:
                yaml.safe_dump(config, file, sort_keys=True)
        actual_hash = digest(config_path).hex()
        if state.get("config_sha256") is None and pristine:
            state["config_sha256"] = actual_hash
        if state.get("config_sha256") != actual_hash:
            raise ValueError("Original experiment configuration was modified")
        with config_path.open(encoding="utf-8") as file:
            if yaml.safe_load(file) != config:
                raise ValueError("Resume configuration differs from original")
    else:
        if study_state["status"] == "running":
            raise ValueError("Study already has a running experiment")
        explicit_id = config["experiment"].get("experiment_id")
        experiment = study / (f"experiment_{explicit_id}" if explicit_id else identifier("experiment"))
        experiment.mkdir(exist_ok=False)
        state = {"id": experiment.name, "study_id": study.name, "status": "planned",
                 "created_at": timestamp(), "algorithm": algorithm,
                 "name": config["experiment"].get("name"),
                 "description": config["experiment"].get("description"),
                 "restart_of": str(restart_of) if restart_of is not None else None,
                 "search_space_version": SEARCH_SPACE_VERSION,
                 "model_implementation_version": MODEL_IMPLEMENTATION_VERSION,
                 "flops_model_version": FLOP_MODEL_VERSION}
        write_json(experiment / "experiment.json", state)
    previous_duration = state.get("duration_seconds", 0) if resume_path is not None else 0
    study_state.update(status="running", updated_at=timestamp())
    state.update(status="running", started_at=timestamp())
    write_json(study / "study.json", study_state)
    write_json(experiment / "experiment.json", state)
    records = []
    start = time.perf_counter()
    try:
        if resume_path is None:
            with (experiment / "config.yaml").open("w", encoding="utf-8") as file:
                yaml.safe_dump(config, file, sort_keys=True)
            state["config_sha256"] = digest(experiment / "config.yaml").hex()
            write_json(experiment / "experiment.json", state)
        seed = int(config["training"]["seed"])
        search_seed = int(config["search"]["seed"])
        seed_everything(seed, config["deterministic"])
        device = torch.device(config.get("device", "cpu"))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        environment = runtime_environment(device)
        if (resume_path is not None and state.get("environment") != environment
                and not (pristine and state.get("environment") is None)):
            raise ValueError("Resume environment differs from original")
        state["environment"] = environment
        state["seed"] = int(config["seed"])
        state["training_seed"] = seed
        state["search_seed"] = search_seed
        if algorithm not in ("random", "gwo", "pso", "nsga2", "evolution", "regularized_evolution"):
            raise ValueError(f"Unknown algorithm: {algorithm}")
        multi = algorithm == "nsga2"
        if algorithm in ("evolution", "regularized_evolution"):
            fitness_protocol = evolution_fitness_protocol(
                config["fitness"]["bounds"], config["fitness"]["weights"])
            LOG.info("Evolution fitness protocol: %s",
                     json.dumps(fitness_protocol, sort_keys=True))
        elif multi:
            fitness_protocol = {
                "mode": "multiobjective",
                "direction": "minimize",
                "objectives": [
                    "maximize macro_f1", "minimize validation loss",
                    "minimize parameters", "minimize FLOPs",
                ],
                "weights_applied": False,
                "bounds": config["fitness"]["bounds"],
                "pareto_reference": config["fitness"]["pareto_reference"],
            }
        else:
            fitness_protocol = None
        if (resume_path is not None and fitness_protocol is not None
                and state.get("fitness_protocol") != fitness_protocol
                and not (pristine and state.get("fitness_protocol") is None)):
            raise ValueError("Resume fitness protocol differs from the original experiment")
        state["fitness_protocol"] = fitness_protocol
        write_json(experiment / "experiment.json", state)
        cache_settings = config.get("cache", {})
        if not isinstance(cache_settings, dict):
            raise ValueError("cache must be a mapping")
        unknown = set(cache_settings) - {"enabled", "directory", "validate", "lock_timeout"}
        if unknown:
            raise ValueError(f"Unknown cache settings: {sorted(unknown)}")
        for key in ("enabled", "validate"):
            if key in cache_settings and not isinstance(cache_settings[key], bool):
                raise ValueError(f"cache.{key} must be a boolean")
        cache_directory = (state.get("cache_directory") if resume_path is not None else None)
        if cache_directory is None:
            cache_directory = cache_settings.get("directory", Path(results_root) / ".evaluation_cache")
        cache = EvaluationCache(cache_directory,
                                enabled=cache_settings.get("enabled", True),
                                validate=cache_settings.get("validate", True),
                                lock_timeout=cache_settings.get("lock_timeout", 3600))
        state["cache_directory"] = str(cache.directory)
        write_json(experiment / "experiment.json", state)
        source_names = ("advanced_blocks.py", "cache.py", "checkpoint.py", "config.py", "data.py",
                        "evaluation.py", "experiment.py", "flops.py", "losses.py",
                        "medical.py", "models.py", "preprocessing.py", "provenance.py",
                        "search_space.py", "training.py")
        source_hashes = {name: file_hash(Path(__file__).parent / name) for name in source_names}
        evaluation_sources = evaluation_source_hashes(Path(__file__).parent)
        search_sources = {str(path.relative_to(Path(__file__).parent)): file_hash(path)
                          for path in sorted((Path(__file__).parent / "optimization").glob("*.py"))}

        def verify_evaluation_sources():
            if evaluation_source_hashes(Path(__file__).parent) != evaluation_sources:
                raise RuntimeError("Evaluation source files changed during the search; restart with a fresh process")

        initial_train, initial_val = loaders(config["dataset"], seed)
        current_data = search_data_fingerprint(config["dataset"], initial_train, initial_val)
        journal_path = experiment / "search_checkpoint.json"
        last_archive = time.perf_counter()

        def save_journal(event=None):
            nonlocal last_archive
            journal["elapsed_seconds"] = previous_duration + time.perf_counter() - start
            payload = {key: value for key, value in journal.items() if key != "checksum"}
            backup_file(journal_path)
            write_json(journal_path, {**payload, "checksum": hash_value(payload)})
            settings = config["checkpoint"]
            now = time.perf_counter()
            interval = settings["archive_interval_seconds"]
            due = ((event == "candidate" and len(journal["records"]) % settings["archive_every_candidates"] == 0)
                   or (event == "generation" and len(journal["generations"]) % settings["archive_every_generations"] == 0)
                   or (interval is not None and now - last_archive >= interval))
            if due:
                archive_snapshot(journal_path, time.time_ns(), settings["retention"])
                last_archive = now

        if resume_path is not None and not pristine:
            def read_journal(path):
                with path.open(encoding="utf-8") as file:
                    value = json.load(file)
                checksum = value.pop("checksum", None)
                if checksum != hash_value(value):
                    raise ValueError("Search checkpoint checksum mismatch")
                return value

            try:
                journal = read_journal(journal_path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                backup = journal_path.with_name(journal_path.name + ".bak")
                if not backup.is_file():
                    raise ValueError("Search checkpoint is corrupt and has no backup") from exc
                LOG.warning("Search checkpoint is corrupt; checking backup: %s", exc)
                journal = read_journal(backup)
                write_json(journal_path, {**journal, "checksum": hash_value(journal)})
            expected = {"version": 1, "config_sha256": state["config_sha256"],
                        "environment": environment, "sources": source_hashes,
                        "search_sources": search_sources, "data_fingerprint": current_data}
            if any(journal.get(key) != value for key, value in expected.items()):
                raise ValueError("Search checkpoint is incompatible with current protocol")
            if journal.get("early_stopping_config") != early_stopping_config:
                raise ValueError(
                    "Search checkpoint NAS early-stopping configuration differs from YAML")
            if nas_early_stopping and (
                    not isinstance(journal.get("early_stopping_state"), dict)
                    or journal.get("completed_iterations")
                    != len(journal.get("generations", []))):
                raise ValueError("Search checkpoint NAS early-stopping state is missing or inconsistent")
            previous_duration = max(previous_duration, journal.get("elapsed_seconds", 0))
        else:
            journal = {"version": 1, "config_sha256": state["config_sha256"],
                       "environment": environment, "sources": source_hashes,
                       "search_sources": search_sources, "data_fingerprint": current_data,
                       "records": [], "pending": None, "generations": []}
            if nas_early_stopping:
                journal.update(
                    early_stopping_config=early_stopping_config,
                    early_stopping_state=initial_state(
                        early_stopping_config, algorithm, hypervolume_reference),
                    completed_iterations=0)
            save_journal()
        state["data_fingerprint"] = current_data
        write_json(experiment / "experiment.json", state)

        def restore_record(record, genome):
            if record["genome"] != asdict(genome):
                raise ValueError("Search checkpoint proposal does not match replay")
            run = experiment / record["run_id"]
            if (not record["run_id"].startswith("run_") or run.parent != experiment
                    or not (run / "checkpoint.pt").is_file()
                    or file_hash(run / "checkpoint.pt") != record["checkpoint_sha256"]):
                raise ValueError("Completed search checkpoint artifact is missing or corrupt")
            objectives(record["metrics"])
            records.append(record)
            return record["metrics"]

        active_choices = resolve_choices(config.get("search_space"))
        optimizer_resume_state = None
        if resume_path is not None and nas_early_stopping and journal["completed_iterations"]:
            completed_iterations = journal["completed_iterations"]
            completed_proposals = min(
                config["search"]["budget"],
                config["search"]["initial_population"]
                + config["search"]["population"] * (completed_iterations - 1))
            if len(journal["records"]) < completed_proposals:
                raise ValueError(
                    "Search journal is missing proposals from a completed iteration")
            for record in journal["records"][:completed_proposals]:
                restore_record(record, Genome(**record["genome"]))
            snapshot = journal["generations"][completed_iterations - 1]
            if algorithm == "nsga2":
                def decode_multi(items):
                    return [nsga2.MultiEvaluation(
                        Genome(**item["genome"]), tuple(item["objectives"]))
                            for item in items]

                optimizer_resume_state = {
                    "completed_iterations": completed_iterations,
                    "history": [nsga2.MultiEvaluation(
                        Genome(**record["genome"]),
                        objectives(record["metrics"])) for record in records],
                    "population": decode_multi(snapshot["population"]),
                    "archive": decode_multi(snapshot["archive"]),
                    "rng": snapshot["rng"],
                }
            else:
                optimizer_resume_state = {
                    "completed_iterations": completed_iterations,
                    "history": [Evaluation(
                        Genome(**record["genome"]),
                        float(record["metrics"]["fitness"])) for record in records],
                    "population": [Evaluation(
                        Genome(**item["genome"]), float(item["fitness"]))
                                   for item in snapshot["population"]],
                    "rng": snapshot["rng"],
                }

        def evaluate(genome):
            validate_genome(genome, active_choices)
            verify_evaluation_sources()
            index = len(records)
            if index < len(journal["records"]):
                return restore_record(journal["records"][index], genome)
            pending = journal["pending"]
            if pending is None:
                orphaned = []
                known = {record["run_id"] for record in journal["records"]}
                for run_file in experiment.glob("run_*/run.json"):
                    if run_file.parent.name in known:
                        continue
                    with run_file.open(encoding="utf-8") as file:
                        candidate = json.load(file)
                    if candidate.get("proposal_index") == index and candidate.get("genome") == asdict(genome):
                        orphaned.append(run_file.parent.name)
                if len(orphaned) > 1:
                    raise ValueError("Multiple unrecorded runs match the pending proposal")
                prefix = config["experiment"].get("run_id")
                run_id = (f"run_{prefix}_{index + 1:06d}" if prefix else identifier("run"))
                if not orphaned and (experiment / run_id).exists():
                    raise FileExistsError(f"Run directory already exists: {run_id}")
                pending = {"run_id": orphaned[0] if orphaned else run_id,
                           "genome": asdict(genome)}
                journal["pending"] = pending
                save_journal()
            if pending["genome"] != asdict(genome) or not pending["run_id"].startswith("run_"):
                raise ValueError("Pending search proposal does not match replay")
            run = experiment / pending["run_id"]
            if run.parent != experiment:
                raise ValueError("Invalid pending run path")
            run.mkdir(exist_ok=True)
            run_file = run / "run.json"
            if run_file.is_file():
                with run_file.open(encoding="utf-8") as file:
                    prior = json.load(file)
                if prior.get("status") == "completed":
                    if file_hash(run / "metrics.json") != prior["metrics_sha256"]:
                        raise ValueError("Completed search metrics are corrupt")
                    with (run / "metrics.json").open(encoding="utf-8") as file:
                        metrics = json.load(file)
                    record = {"run_id": run.name, "genome": asdict(genome), "metrics": metrics,
                              "architecture_id": prior["architecture_id"],
                              "evaluation_id": prior["evaluation_id"],
                              "training_seconds": prior["training_seconds"],
                              "evaluation_seconds": prior["duration_seconds"],
                              "epochs_completed": 0 if prior["cache_hit"] else prior["epochs_completed"],
                              "cache_hit": prior["cache_hit"], "checkpoint_sha256": prior["checkpoint_sha256"]}
                    result = restore_record(record, genome)
                    journal["records"].append(record)
                    journal["pending"] = None
                    save_journal("candidate")
                    return result
            run_state = {"id": run.name, "status": "planned", "seed": seed,
                         "created_at": timestamp(),
                         "genome": asdict(genome), "proposal_index": index}
            write_json(run / "run.json", run_state)
            run_state.update(status="running", started_at=timestamp())
            write_json(run / "run.json", run_state)
            run_start = time.perf_counter()
            try:
                seed_everything(seed, config["deterministic"])
                train_loader, val_loader = loaders(config["dataset"], seed)
                fingerprint = search_data_fingerprint(config["dataset"], train_loader, val_loader)
                if "data_fingerprint" in state and state["data_fingerprint"] != fingerprint:
                    raise ValueError("Search dataset or split changed during the experiment")
                state["data_fingerprint"] = fingerprint
                run_state["data_fingerprint"] = fingerprint
                loss_config = resolve_loss(config["dataset"], config["training"], train_loader,
                                           int(config["dataset"]["num_classes"]))
                run_state["effective_loss"] = loss_config
                architecture = decode_architecture(
                    genome, int(config["dataset"]["num_classes"]), config["model"])
                architecture["implementation_sources"] = {
                    name: source_hashes[name] for name in ("models.py", "advanced_blocks.py")}
                latency_settings: dict[str, object] = {"enabled": config["search"]["measure_latency"]}
                if latency_settings["enabled"]:
                    latency_settings.update(batch_size=config["search"]["latency_batch_size"],
                                            warmup=config["search"]["latency_warmup"],
                                            repeats=config["search"]["latency_repeats"])
                protocol = {"evaluation_protocol": CANDIDATE_EVALUATION_PROTOCOL,
                            "dataset": evaluation_dataset_config(config["dataset"]),
                            "data_and_split_fingerprint": fingerprint, "training": config["training"],
                            "effective_loss": loss_config, "seed": seed,
                            "environment": state["environment"], "sources": evaluation_sources,
                            "flops_version": FLOP_MODEL_VERSION}
                recovery = run / "latest.pt"
                architecture_id, recovery_id = identities(architecture, protocol)
                if cache.enabled:
                    recovery_dir = cache.directory / "recovery"
                    recovery_dir.mkdir(parents=True, exist_ok=True)
                    recovery = recovery_dir / f"{recovery_id}.pt"

                def compute():
                    if not config["deterministic"] and recovery.exists():
                        raise ValueError("Exact candidate recovery requires deterministic algorithms")
                    model = HybridClassifier(genome, int(config["dataset"]["num_classes"]),
                                             config["model"]).to(device)
                    shape = validate_model(model, device)
                    cost = model_cost(model)
                    decoded = decode_architecture(
                        genome, int(config["dataset"]["num_classes"]), config["model"])
                    decoded["feature_shape"] = list(shape)
                    decoded["implementation_sources"] = architecture["implementation_sources"]
                    decoded["stem"].update(id=genome.stem, stride=4,
                                           **cost["components"]["stem"])
                    for index, stage in enumerate(decoded["stages"]):
                        stage.update(id=stage["family"], downsampling=index != 0,
                                     **cost["components"][f"stages.{index}"])
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    seed_everything(seed, config["deterministic"])
                    training_start = time.perf_counter()
                    history, best = train(model, train_loader, val_loader, config["training"],
                                          device, run / "checkpoint.pt", loss_config=loss_config,
                                          recovery_path=recovery, recovery_identity=recovery_id,
                                          checkpoint_options=config["checkpoint"],
                                          on_epoch_checkpoint=save_journal,
                                          checkpoint_metadata={
                                              "architecture_id": architecture_id,
                                              "evaluation_id": recovery_id,
                                              "search_space_version": SEARCH_SPACE_VERSION,
                                              "model_implementation_version":
                                                  MODEL_IMPLEMENTATION_VERSION,
                                          })
                    training_seconds = time.perf_counter() - training_start
                    if recovery is not None:
                        progress = load_training_recovery(recovery)
                        training_seconds = progress["training_seconds"]
                    checkpoint_metric = (
                        "loss" if config["training"].get(
                            "checkpoint_monitor", "validation_macro_f1") == "validation_loss"
                        else "macro_f1")
                    checkpoint_epoch = min if checkpoint_metric == "loss" else max
                    best_epoch = checkpoint_epoch(
                        (item for item in history if item["validation"] is not None),
                        key=lambda item: item["validation"][checkpoint_metric])["epoch"]
                    stopping_epoch = history[-1]["epoch"]
                    timing = (latency(model, input_shape=(config["search"]["latency_batch_size"], 3, 224, 224),
                                      warmup=config["search"]["latency_warmup"],
                                      repeats=config["search"]["latency_repeats"])
                              if config["search"]["measure_latency"] else None)
                    peak_gpu = ({"allocated_bytes": torch.cuda.max_memory_allocated(device),
                                 "reserved_bytes": torch.cuda.max_memory_reserved(device)}
                                if device.type == "cuda" else None)
                    metrics = {**best, **cost, "latency": timing,
                               "best_epoch": best_epoch, "stopping_epoch": stopping_epoch,
                               "total_epochs": len(history), "training_duration_seconds": training_seconds,
                               "checkpoint_monitor": config["training"].get(
                                   "checkpoint_monitor", "validation_macro_f1"),
                               "early_stopped": stopping_epoch < int(config["training"]["epochs"]),
                               "peak_gpu_memory": peak_gpu}
                    return {"architecture_id": architecture_id,
                            "evaluation_id": recovery_id,
                            "metrics": metrics,
                            "training_seconds": training_seconds, "checkpoint": str(run / "checkpoint.pt"),
                            "result": {"history": history, "architecture": decoded,
                                       "model_summary": str(model),
                                       "latency_settings": latency_settings,
                                       "source_experiment_config_sha256": state["config_sha256"]}}

                def validate_result(entry):
                    verify_evaluation_sources()
                    metadata = entry["result"]
                    history = metadata["history"]
                    decoded = metadata["architecture"]
                    measured_settings = metadata["latency_settings"]
                    if (not isinstance(history, list) or not history
                            or any(not isinstance(item, dict) for item in history)
                            or not any(item.get("validation") is not None for item in history)
                            or decoded["genome"] != asdict(genome)
                            or len(decoded["stages"]) != 4 or "stem" not in decoded
                            or decoded.get("model_implementation_version")
                            != MODEL_IMPLEMENTATION_VERSION
                            or decoded.get("search_space_version") != SEARCH_SPACE_VERSION
                            or decoded.get("implementation_sources")
                            != architecture["implementation_sources"]
                            or not isinstance(metadata["model_summary"], str)
                            or not isinstance(measured_settings, dict)
                            or not isinstance(measured_settings.get("enabled"), bool)
                            or not isinstance(metadata["source_experiment_config_sha256"], str)
                            or len(metadata["source_experiment_config_sha256"]) != 64):
                        raise ValueError("Cached candidate result is incomplete")
                    timing = entry["metrics"]["latency"]
                    if measured_settings["enabled"]:
                        if (set(measured_settings) != {"enabled", "batch_size", "warmup", "repeats"}
                                or any(type(measured_settings[key]) is not int
                                       for key in ("batch_size", "warmup", "repeats"))
                                or measured_settings["batch_size"] < 1 or measured_settings["warmup"] < 0
                                or measured_settings["repeats"] < 1 or not isinstance(timing, dict)
                                or timing.get("input_shape") != [measured_settings["batch_size"], 3, 224, 224]
                                or timing.get("warmup") != measured_settings["warmup"]
                                or timing.get("repeats") != measured_settings["repeats"]
                                or not isinstance(timing.get("milliseconds_per_batch"), (int, float))
                                or not math.isfinite(timing["milliseconds_per_batch"])
                                or timing["milliseconds_per_batch"] < 0
                                or not isinstance(timing.get(
                                    "standard_deviation_milliseconds_per_batch"), (int, float))
                                or not math.isfinite(
                                    timing["standard_deviation_milliseconds_per_batch"])
                                or timing["standard_deviation_milliseconds_per_batch"] < 0
                                or timing.get("device") != str(device)):
                            raise ValueError("Cached latency provenance is invalid")
                    elif measured_settings != {"enabled": False} or timing is not None:
                        raise ValueError("Cached latency provenance is invalid")
                    for index, item in enumerate(history, start=1):
                        if item.get("epoch") != index:
                            raise ValueError("Cached training history is incomplete")
                        for split in ("train", "validation"):
                            values = item[split]
                            if split == "validation" and values is None:
                                continue
                            if not isinstance(values, dict) or not {"loss", "macro_f1"} <= set(values):
                                raise ValueError("Cached training history metrics are incomplete")
                    matrix = entry["metrics"]["confusion_matrix"]
                    classes = int(config["dataset"]["num_classes"])
                    if (not isinstance(matrix, list) or len(matrix) != classes
                            or any(not isinstance(row, list) or len(row) != classes for row in matrix)
                            or any(type(value) is not int or value < 0 for row in matrix for value in row)):
                        raise ValueError("Cached confusion matrix is invalid")
                    if cache.validate:
                        try:
                            checkpoint_data = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
                        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError,
                                zipfile.BadZipFile) as exc:
                            raise ValueError("Cached checkpoint cannot be loaded") from exc
                        checkpoint_monitor = config["training"].get(
                            "checkpoint_monitor", "validation_macro_f1")
                        checkpoint_metric = (
                            "loss" if checkpoint_monitor == "validation_loss" else "macro_f1")
                        if (not isinstance(checkpoint_data, dict)
                                or not isinstance(checkpoint_data.get("model"), dict)
                                or not checkpoint_data["model"]
                                or not isinstance(checkpoint_data.get("optimizer"), dict)
                                or checkpoint_data.get("checkpoint_monitor") != checkpoint_monitor
                                or not isinstance(checkpoint_data.get("validation"), dict)
                                or checkpoint_data.get("architecture_metadata") != {
                                    "architecture_id": entry["architecture_id"],
                                    "evaluation_id": entry["evaluation_id"],
                                    "search_space_version": SEARCH_SPACE_VERSION,
                                    "model_implementation_version":
                                        MODEL_IMPLEMENTATION_VERSION,
                                }
                                or checkpoint_data["validation"].get("macro_f1")
                                != entry["metrics"]["macro_f1"]
                                or checkpoint_data["validation"].get(checkpoint_metric)
                                != entry["metrics"].get(checkpoint_metric)):
                            raise ValueError("Cached checkpoint is invalid")

                evaluated = cache.get_or_evaluate(architecture, protocol, compute,
                                                  validate_result=validate_result)
                verify_evaluation_sources()
                history = evaluated["result"]["history"]
                metrics = evaluated["metrics"].copy()
                best = metrics
                training_seconds = 0.0 if evaluated["cache_hit"] else evaluated["training_seconds"]
                checkpoint = Path(evaluated["checkpoint"])
                if not latency_settings["enabled"]:
                    metrics["latency"] = None
                    latency_source = "disabled"
                elif evaluated["cache_hit"] and evaluated["result"]["latency_settings"] != latency_settings:
                    model = HybridClassifier(genome, int(config["dataset"]["num_classes"]),
                                             config["model"]).to(device)
                    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=True)
                    model.load_state_dict(checkpoint_data["model"])
                    metrics["latency"] = latency(
                        model, input_shape=(config["search"]["latency_batch_size"], 3, 224, 224),
                        warmup=config["search"]["latency_warmup"],
                        repeats=config["search"]["latency_repeats"])
                    latency_source = "remeasured"
                else:
                    latency_source = "cached" if evaluated["cache_hit"] else "measured"
                if checkpoint.resolve() != (run / "checkpoint.pt").resolve():
                    shutil.copyfile(checkpoint, run / "checkpoint.pt")
                write_json(run / "architecture.json", evaluated["result"]["architecture"])
                (run / "model_summary.txt").write_text(evaluated["result"]["model_summary"], encoding="utf-8")
                if algorithm in ("evolution", "regularized_evolution"):
                    breakdown = evolution_fitness_components(
                        metrics, config["fitness"]["bounds"], config["fitness"]["weights"])
                    metrics["fitness"] = breakdown["total"]
                    metrics["fitness_components"] = breakdown["weighted_components"]
                    metrics["fitness_normalized_components"] = breakdown["normalized_components"]
                    LOG.info(
                        "Evolution candidate %s fitness=%.8g components=%s normalized=%s",
                        run.name, metrics["fitness"],
                        json.dumps(metrics["fitness_components"], sort_keys=True),
                        json.dumps(metrics["fitness_normalized_components"], sort_keys=True))
                elif not multi:
                    metrics["fitness"] = weighted_fitness(
                        metrics, config["fitness"]["bounds"], config["fitness"]["weights"])
                write_json(run / "history.json", history)
                save_curves(history, run / "training_curves.png")
                save_confusion(best["confusion_matrix"], run / "confusion_matrix.png")
                with (run / "history.csv").open("w", newline="", encoding="utf-8") as file:
                    fields = ["epoch", "train_loss", "validation_loss", "train_macro_f1",
                              "validation_macro_f1", "learning_rate", "next_learning_rate",
                              "learning_rate_changed", "checkpoint_monitor", "checkpoint_epoch",
                              "best_validation_loss", "early_stopping_counter",
                              "early_stopping_best", "early_stopping_patience"]
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    for entry in history:
                        validation = entry["validation"]
                        writer.writerow({"epoch": entry["epoch"],
                                         "train_loss": entry["train"]["loss"],
                                         "validation_loss": validation["loss"] if validation else "",
                                         "train_macro_f1": entry["train"]["macro_f1"],
                                         "validation_macro_f1": validation["macro_f1"] if validation else "",
                                         "learning_rate": entry["learning_rate"],
                                         "next_learning_rate": entry["next_learning_rate"],
                                         "learning_rate_changed": entry["learning_rate_changed"],
                                         "checkpoint_monitor": entry["checkpoint_monitor"],
                                         "checkpoint_epoch": entry["checkpoint_epoch"],
                                         "best_validation_loss": entry["best_validation_loss"],
                                         "early_stopping_counter": entry["early_stopping_counter"],
                                         "early_stopping_best": entry["early_stopping_best"],
                                         "early_stopping_patience": entry["early_stopping_patience"]})
                write_json(run / "metrics.json", metrics)
                run_state.update(status="completed", duration_seconds=time.perf_counter() - run_start,
                                 training_seconds=training_seconds, epochs_completed=len(history),
                                 search_space_version=SEARCH_SPACE_VERSION,
                                 model_implementation_version=MODEL_IMPLEMENTATION_VERSION,
                                 best_epoch=metrics["best_epoch"],
                                 stopping_epoch=metrics["stopping_epoch"],
                                 total_epochs=metrics["total_epochs"],
                                 early_stopped=metrics["early_stopped"],
                                 best_validation_macro_f1=metrics["macro_f1"],
                                 best_validation_loss=metrics["loss"],
                                 peak_gpu_memory=metrics["peak_gpu_memory"],
                                 checkpoint="checkpoint.pt", finished_at=timestamp(),
                                 architecture_id=evaluated["architecture_id"],
                                 evaluation_id=evaluated["evaluation_id"],
                                 cache_hit=evaluated["cache_hit"],
                                 latency_source=latency_source,
                                 original_training_seconds=evaluated["training_seconds"],
                                 source_experiment_config_sha256=evaluated["result"]["source_experiment_config_sha256"],
                                 checkpoint_sha256=file_hash(run / "checkpoint.pt"),
                                 metrics_sha256=file_hash(run / "metrics.json"))
                write_json(run / "run.json", run_state)
                record = {"run_id": run.name, "genome": asdict(genome), "metrics": metrics,
                          "architecture_id": evaluated["architecture_id"],
                          "evaluation_id": evaluated["evaluation_id"],
                          "training_seconds": training_seconds,
                          "evaluation_seconds": run_state["duration_seconds"],
                          "epochs_completed": 0 if evaluated["cache_hit"] else len(history),
                          "cache_hit": evaluated["cache_hit"],
                          "checkpoint_sha256": run_state["checkpoint_sha256"]}
                journal["records"].append(record)
                journal["pending"] = None
                save_journal("candidate")
                records.append(record)
                return metrics
            except KeyboardInterrupt:
                if run_state["status"] != "completed":
                    run_state.update(status="interrupted", duration_seconds=time.perf_counter() - run_start,
                                     finished_at=timestamp())
                    write_json(run / "run.json", run_state)
                raise
            except Exception:
                if run_state["status"] != "completed":
                    run_state.update(status="failed", duration_seconds=time.perf_counter() - run_start,
                                     error=traceback.format_exc(), finished_at=timestamp())
                    write_json(run / "run.json", run_state)
                raise

        early_stopping_state = (
            (journal["early_stopping_state"] if optimizer_resume_state is not None
             else initial_state(early_stopping_config, algorithm, hypervolume_reference))
            if nas_early_stopping else None)

        def save_generation(generation, population_state, archive_state, rng_state,
                            next_early_stopping_state):
            entry = {"generation": generation, "population": population_state,
                     "archive": archive_state, "rng": rng_state,
                     "early_stopping": next_early_stopping_state}
            if archive_state:
                entry["quality"] = front_quality(
                    [item["objectives"] for item in archive_state],
                    config["fitness"]["bounds"], config["fitness"]["pareto_reference"])
            generations = journal["generations"]
            if generation <= len(generations):
                if generations[generation - 1] != entry:
                    raise ValueError("Search generation state does not match replay")
                journal["early_stopping_state"] = next_early_stopping_state
                journal["completed_iterations"] = generation
            elif generation == len(generations) + 1:
                generations.append(entry)
                journal["early_stopping_state"] = next_early_stopping_state
                journal["completed_iterations"] = generation
                save_journal("generation")
            else:
                raise ValueError("Search generation checkpoint is out of sequence")

        def next_early_stopping_state(generation, archive_state=None):
            nonlocal early_stopping_state
            current_best_macro_f1 = max(
                record["metrics"]["macro_f1"] for record in records)
            current_best_fitness = (
                min(record["metrics"]["fitness"] for record in records)
                if algorithm in ("evolution", "regularized_evolution") else None)
            current_hypervolume = None
            outside_reference_count = 0
            if algorithm == "nsga2":
                quality = front_quality(
                    [item["objectives"] for item in archive_state],
                    config["fitness"]["bounds"],
                    hypervolume_reference)
                current_hypervolume = quality["hypervolume"]
                outside_reference_count = quality["outside_reference_count"]
            reached_budget = len(records) >= config["search"]["budget"]
            updated = advance_state(
                early_stopping_state, generation,
                macro_f1=current_best_macro_f1,
                fitness=current_best_fitness,
                hypervolume=current_hypervolume,
                outside_reference_count=outside_reference_count,
                proposal_budget_reached=reached_budget)
            early_stopping_state = updated
            return updated

        def nsga_generation(generation, population, archive, rng):
            def encode(items):
                return [{"genome": asdict(item.genome), "objectives": list(item.objectives)}
                        for item in items]
            archive_state = encode(archive)
            state_at_iteration = next_early_stopping_state(generation, archive_state)
            save_generation(generation, encode(population), archive_state, rng,
                            state_at_iteration)
            return state_at_iteration["early_stopping_stop_reason"] is not None

        def evolution_generation(generation, population, rng):
            encoded = [{"genome": asdict(item.genome), "fitness": item.score} for item in population]
            state_at_iteration = next_early_stopping_state(generation)
            save_generation(generation, encoded, [], rng, state_at_iteration)
            return state_at_iteration["early_stopping_stop_reason"] is not None

        args = dict(population=int(config["search"]["population"]),
                    iterations=int(config["search"]["iterations"]), seed=search_seed)
        if optimizer_resume_state is not None:
            args["resume_state"] = optimizer_resume_state
        already_stopped = (optimizer_resume_state is not None
                           and early_stopping_state["early_stopping_stop_reason"] is not None)
        if not already_stopped:
            if multi:
                args["choices"] = resolve_choices(config.get("search_space"))
                args["crossover_probability"] = config["search"].get("crossover_probability", 1.0)
                args["mutation_probability"] = config["search"].get("mutation_probability")
                args["archive_size"] = config["search"]["archive_size"]
                args["initial_population"] = config["search"]["initial_population"]
                args["budget"] = config["search"]["budget"]
                args["duplicate_policy"] = config["search"]["duplicate_policy"]
                args["on_generation"] = nsga_generation
                nsga2.search(evaluate, **args)
            else:
                methods = {"random": random_search.search, "gwo": gwo.search, "pso": pso.search,
                           "evolution": evolution.search, "regularized_evolution": evolution.search}
                if algorithm in ("evolution", "regularized_evolution"):
                    args["tournament_size"] = config["search"].get("tournament_size", 3)
                    args["choices"] = resolve_choices(config.get("search_space"))
                    args["initial_population"] = config["search"]["initial_population"]
                    args["budget"] = config["search"]["budget"]
                    args["duplicate_policy"] = config["search"]["duplicate_policy"]
                    args["mutation_probability"] = config["search"]["mutation_probability"]
                    args["on_generation"] = evolution_generation
                methods[algorithm](lambda genome: evaluate(genome)["fitness"], **args)
        vectors = [objectives(record["metrics"]) for record in records]
        pareto = pareto_indices(vectors)
        summary = {"evaluations": len(records),
                   "cache_hits": sum(r["cache_hit"] for r in records),
                   "training_runs": sum(not r["cache_hit"] for r in records),
                   "unique_genomes": len({tuple(record["genome"].values()) for record in records}),
                   "total_training_seconds": sum(record["training_seconds"] for record in records),
                   "total_training_epochs": sum(record["epochs_completed"] for record in records),
                   "pareto_run_ids": [records[i]["run_id"] for i in pareto],
                   "pareto_objectives": [list(vectors[i]) for i in pareto],
                   "pareto_objective_ranges": [
                       [min(vectors[i][axis] for i in pareto), max(vectors[i][axis] for i in pareto)]
                       for axis in range(4)],
                   "best_macro_f1": max(r["metrics"]["macro_f1"] for r in records),
                   "best_loss": min(r["metrics"]["loss"] for r in records),
                   "min_parameters": min(r["metrics"]["parameters"] for r in records),
                   "min_flops": min(r["metrics"]["flops"] for r in records),
                   "fitness_protocol": fitness_protocol}
        if algorithm in ("evolution", "regularized_evolution"):
            normalized_names = ("macro_f1", "loss", "parameters", "flops")
            summary["fitness_component_ranges"] = {
                name: {
                    "min": min(record["metrics"]["fitness_components"][name]
                               for record in records),
                    "max": max(record["metrics"]["fitness_components"][name]
                               for record in records),
                }
                for name in normalized_names
            }
            summary["fitness_normalized_component_ranges"] = {
                name: {
                    "min": min(record["metrics"]["fitness_normalized_components"][name]
                               for record in records),
                    "max": max(record["metrics"]["fitness_normalized_components"][name]
                               for record in records),
                }
                for name in normalized_names
            }
            LOG.info("Evolution fitness weighted-component ranges: %s",
                     json.dumps(summary["fitness_component_ranges"], sort_keys=True))
            LOG.info("Evolution fitness normalized-component ranges: %s",
                     json.dumps(summary["fitness_normalized_component_ranges"], sort_keys=True))
        total_runtime = previous_duration + time.perf_counter() - start
        if nas_early_stopping:
            completed_iterations = journal["completed_iterations"]
            maximum_proposals = min(
                config["search"]["budget"],
                config["search"]["initial_population"]
                + config["search"]["population"] * (config["search"]["iterations"] - 1))
            total_proposals = len(records)
            candidate_evaluation_seconds = [
                float(record["evaluation_seconds"]) for record in records]
            average_candidate_evaluation_seconds = (
                sum(candidate_evaluation_seconds) / len(candidate_evaluation_seconds))
            training_records = [record for record in records if not record["cache_hit"]]
            average_candidate_epochs = (
                sum(record["epochs_completed"] for record in training_records)
                / len(training_records) if training_records else 0.0)
            remaining_proposals = max(0, maximum_proposals - total_proposals)
            early_stopping_triggered = early_stopping_state[
                "early_stopping_stop_reason"] in (
                    "fitness_no_improvement", "hypervolume_no_improvement")
            estimated_time_saved = (
                remaining_proposals * average_candidate_evaluation_seconds
                if early_stopping_triggered else 0.0)
            summary.update({
                "configured_max_iterations": config["search"]["iterations"],
                "completed_iterations": completed_iterations,
                "configured_population_size": config["search"]["population"],
                "total_proposals": total_proposals,
                "maximum_proposals": maximum_proposals,
                "early_stopping_enabled": early_stopping_config["enabled"],
                "early_stopping_triggered": early_stopping_triggered,
                "early_stopping_patience": early_stopping_config["patience"],
                "early_stopping_min_iterations": early_stopping_config["min_iterations"],
                "early_stopping_min_delta": early_stopping_config["min_delta"],
                "best_hypervolume": early_stopping_state["best_hypervolume"],
                "hypervolume_reference_point": hypervolume_reference,
                "hypervolume_outside_reference_count":
                    early_stopping_state["hypervolume_outside_reference_count"],
                "hypervolume_outside_reference_count_total": sum(
                    entry["early_stopping"]["hypervolume_outside_reference_count"]
                    for entry in journal["generations"]),
                "stop_reason": early_stopping_state["early_stopping_stop_reason"],
                "total_runtime": total_runtime,
                "total_runtime_seconds": total_runtime,
                "average_candidate_epochs": average_candidate_epochs,
                "average_candidate_evaluation_seconds": average_candidate_evaluation_seconds,
                "estimated_runtime_at_max_iterations_seconds":
                    total_runtime + remaining_proposals * average_candidate_evaluation_seconds,
                "estimated_time_saved_seconds": estimated_time_saved,
                "early_stopping_state": early_stopping_state,
            })
        if not multi:
            summary["best_fitness"] = min(r["metrics"]["fitness"] for r in records)
            summary["best_fitness_run_id"] = min(records, key=lambda r: r["metrics"]["fitness"])["run_id"]
        if multi and journal["generations"]:
            summary["pareto_archive"] = journal["generations"][-1]["archive"]
            summary["hypervolume_history"] = [entry["quality"]["hypervolume"]
                                               for entry in journal["generations"]]
            summary["diversity_history"] = [entry["quality"]["mean_nearest_neighbor_distance"]
                                            for entry in journal["generations"]]
        write_json(experiment / "summary.json", summary)
        with (experiment / "results.csv").open("w", newline="", encoding="utf-8") as file:
            fields = [
                "run_id", "algorithm", "search_seed", "training_seed", "architecture_id",
                "evaluation_id", "stem", "stage1", "stage2", "stage3", "stage4",
                "macro_f1", "accuracy", "balanced_accuracy", "loss", "parameters",
                "training_parameters", "inference_parameters", "flops", "best_epoch",
                "stopping_epoch", "total_epochs", "training_duration_seconds",
                "evaluation_seconds", "latency_mean_ms", "latency_std_ms", "peak_gpu_allocated_bytes",
                "peak_gpu_reserved_bytes", "cache_hit", "fitness",
                "fitness_macro_f1_component", "fitness_loss_component",
                "fitness_parameters_component", "fitness_flops_component",
                "normalized_macro_f1", "normalized_loss", "normalized_parameters",
                "normalized_flops",
            ]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for record in records:
                metrics = record["metrics"]
                timing = metrics["latency"]
                components = metrics.get("fitness_components", {})
                normalized = metrics.get("fitness_normalized_components", {})
                writer.writerow({
                    "run_id": record["run_id"], "algorithm": algorithm,
                    "search_seed": search_seed, "training_seed": seed,
                    "architecture_id": record.get("architecture_id"),
                    "evaluation_id": record.get("evaluation_id"),
                    **record["genome"],
                    **{key: metrics[key] for key in (
                        "macro_f1", "accuracy", "balanced_accuracy", "loss", "parameters",
                        "training_parameters", "inference_parameters", "flops", "best_epoch",
                        "stopping_epoch", "total_epochs", "training_duration_seconds")},
                    "evaluation_seconds": record["evaluation_seconds"],
                    "latency_mean_ms": (timing["milliseconds_per_batch"] if timing else None),
                    "latency_std_ms": (timing.get("standard_deviation_milliseconds_per_batch")
                                       if timing else None),
                    "peak_gpu_allocated_bytes": (
                        metrics["peak_gpu_memory"]["allocated_bytes"]
                        if metrics["peak_gpu_memory"] else None),
                    "peak_gpu_reserved_bytes": (
                        metrics["peak_gpu_memory"]["reserved_bytes"]
                        if metrics["peak_gpu_memory"] else None),
                    "cache_hit": record["cache_hit"],
                    "fitness": metrics.get("fitness"),
                    "fitness_macro_f1_component": components.get("macro_f1"),
                    "fitness_loss_component": components.get("loss"),
                    "fitness_parameters_component": components.get("parameters"),
                    "fitness_flops_component": components.get("flops"),
                    "normalized_macro_f1": normalized.get("macro_f1"),
                    "normalized_loss": normalized.get("loss"),
                    "normalized_parameters": normalized.get("parameters"),
                    "normalized_flops": normalized.get("flops"),
                })
        state.update(status="completed", duration_seconds=total_runtime,
                     finished_at=timestamp())
        if nas_early_stopping:
            for key in (
                    "configured_max_iterations", "completed_iterations",
                    "configured_population_size", "total_proposals",
                    "early_stopping_enabled", "early_stopping_triggered",
                    "early_stopping_patience", "early_stopping_min_iterations",
                    "early_stopping_min_delta", "best_macro_f1", "best_hypervolume",
                    "stop_reason", "total_runtime", "hypervolume_reference_point"):
                state[key] = summary[key]
            state["early_stopping_state"] = early_stopping_state
    except KeyboardInterrupt:
        state.update(status="interrupted", duration_seconds=previous_duration + time.perf_counter() - start,
                     finished_at=timestamp())
        raise
    except Exception:
        state.update(status="failed", duration_seconds=previous_duration + time.perf_counter() - start,
                     error=traceback.format_exc(), finished_at=timestamp())
        raise
    finally:
        write_json(experiment / "experiment.json", state)
        statuses = []
        for file in study.glob("experiment_*/experiment.json"):
            with file.open(encoding="utf-8") as stream:
                statuses.append(json.load(stream)["status"])
        study_state["status"] = ("failed" if "failed" in statuses
                                 else "running" if "running" in statuses
                                 else "interrupted" if "interrupted" in statuses
                                 else "planned" if "planned" in statuses else "completed")
        study_state["updated_at"] = timestamp()
        write_json(study / "study.json", study_state)
        update_study_readme(study, study_state)
    return experiment
