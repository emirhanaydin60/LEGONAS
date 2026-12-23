"""Resolve and validate supported experiment configuration before a search."""

import copy
import math
import re
from pathlib import Path

import yaml

from .optimization.fitness import DEFAULT_WEIGHTS, EVOLUTION_WEIGHTS, NAMES, weighted_fitness
from .search_space import resolve_choices


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, (str, int, float, bool)) or key in result:
            raise ValueError(f"Duplicate or invalid YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_config(path):
    def read_yaml(source):
        with source.open(encoding="utf-8") as file:
            data = yaml.load(file, Loader=UniqueKeyLoader)
        if not isinstance(data, dict):
            raise ValueError(f"Configuration must be a mapping: {source}")
        return data

    def merge(base, overrides):
        result = copy.deepcopy(base)
        for key, value in overrides.items():
            result[key] = (merge(result[key], value) if key in result
                           and isinstance(result[key], dict) and isinstance(value, dict)
                           else copy.deepcopy(value))
        return result

    def expand_section(section, value, source, stack):
        if not isinstance(value, dict) or "preset" not in value:
            return value
        preset = value["preset"]
        if not isinstance(preset, str) or not preset:
            raise ValueError(f"{section}.preset must be a nonempty path")
        target = (source.parent / preset).resolve()
        if target in stack:
            raise ValueError(f"Cyclic configuration preset: {target}")
        base = read_yaml(target)
        if set(base) == {section}:
            base = base[section]
        if not isinstance(base, dict):
            raise ValueError(f"{section} preset must be a mapping: {target}")
        base = expand_section(section, base, target, stack | {target})
        return merge(base, {key: item for key, item in value.items() if key != "preset"})

    path = Path(path).resolve()
    result = read_yaml(path)
    for section in ("experiment", "dataset", "search_space", "search", "training", "fitness", "cache",
                    "checkpoint"):
        if section in result:
            result[section] = expand_section(section, result[section], path, {path})
    return result


def _mapping_keys(value, name, allowed, required=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    unknown, missing = set(value) - set(allowed), set(required) - set(value)
    if unknown:
        raise ValueError(f"Unknown {name} settings: {sorted(unknown)}")
    if missing:
        raise ValueError(f"Missing {name} settings: {sorted(missing)}")


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value, name, minimum=None, maximum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if ((minimum is not None and value < minimum) or (maximum is not None and value > maximum)
            or (positive and value <= 0)):
        raise ValueError(f"{name} is out of range")


def resolve_config(raw):
    _mapping_keys(raw, "configuration",
                  ("schema_version", "experiment", "seed", "device", "deterministic", "dataset", "training", "search",
                   "search_space", "model", "fitness", "cache", "checkpoint", "campaign"),
                  ("seed", "dataset", "training", "search", "fitness"))
    config = copy.deepcopy(raw)
    config.setdefault("schema_version", 1)
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema_version")
    experiment = config.setdefault("experiment", {})
    _mapping_keys(experiment, "experiment",
                  ("name", "description", "study_id", "experiment_id", "run_id", "output_dir"))
    for key in ("name", "description", "output_dir"):
        if key in experiment and (not isinstance(experiment[key], str) or not experiment[key].strip()):
            raise ValueError(f"experiment.{key} must be a nonempty string")
    for key in ("study_id", "experiment_id", "run_id"):
        if key in experiment:
            value = experiment[key]
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
                raise ValueError(f"experiment.{key} must be 1-64 letters, digits, underscores or hyphens")
    _integer(config["seed"], "seed", 0)
    if config["seed"] > 2**32 - 1:
        raise ValueError("seed must fit NumPy's 32-bit seed range")
    config.setdefault("device", "cpu")
    if not isinstance(config["device"], str) or not config["device"]:
        raise ValueError("device must be a nonempty string")
    config.setdefault("deterministic", True)
    if type(config["deterministic"]) is not bool:
        raise ValueError("deterministic must be a boolean")

    if "campaign" in config:
        campaign = config["campaign"]
        _mapping_keys(campaign, "campaign",
                      ("algorithms", "seeds", "target_proposals_per_run",
                       "time_budget_hours", "baseline_seconds_per_epoch"),
                      ("algorithms", "seeds", "target_proposals_per_run",
                       "time_budget_hours", "baseline_seconds_per_epoch"))
        if (not isinstance(campaign["algorithms"], list) or not campaign["algorithms"]
                or any(name not in ("evolution", "nsga2") for name in campaign["algorithms"])
                or len(campaign["algorithms"]) != len(set(campaign["algorithms"]))):
            raise ValueError("campaign.algorithms must be unique Evolution/NSGA-II names")
        if (not isinstance(campaign["seeds"], list) or not campaign["seeds"]
                or any(isinstance(seed, bool) or not isinstance(seed, int)
                       or not 0 <= seed <= 2**32 - 1 for seed in campaign["seeds"])
                or len(campaign["seeds"]) != len(set(campaign["seeds"]))):
            raise ValueError("campaign.seeds must be unique 32-bit unsigned integers")
        _integer(campaign["target_proposals_per_run"], "campaign.target_proposals_per_run", 1)
        _number(campaign["time_budget_hours"], "campaign.time_budget_hours", positive=True)
        _number(campaign["baseline_seconds_per_epoch"],
                "campaign.baseline_seconds_per_epoch", positive=True)

    model = config.setdefault("model", {})
    _mapping_keys(model, "model", ("widths", "expansion_ratio", "large_kernel_size",
                                   "attention_heads", "classifier_dropout", "uib_start_dw",
                                   "uib_middle_dw", "uib_end_dw"))
    model.setdefault("widths", [32, 64, 128, 256])
    model.setdefault("expansion_ratio", 4)
    model.setdefault("large_kernel_size", 7)
    model.setdefault("attention_heads", 4)
    model.setdefault("classifier_dropout", 0.0)
    model.setdefault("uib_start_dw", True)
    model.setdefault("uib_middle_dw", True)
    model.setdefault("uib_end_dw", False)
    widths = model["widths"]
    if (not isinstance(widths, list) or len(widths) != 4
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or value < 16 or value % 16 for value in widths)):
        raise ValueError("model.widths must contain four positive multiples of 16")
    _integer(model["expansion_ratio"], "model.expansion_ratio", 1)
    _integer(model["large_kernel_size"], "model.large_kernel_size", 3)
    if model["large_kernel_size"] % 2 == 0:
        raise ValueError("model.large_kernel_size must be odd")
    _integer(model["attention_heads"], "model.attention_heads", 1)
    _number(model["classifier_dropout"], "model.classifier_dropout", minimum=0)
    if model["classifier_dropout"] >= 1:
        raise ValueError("model.classifier_dropout must be less than one")
    for key in ("uib_start_dw", "uib_middle_dw", "uib_end_dw"):
        if type(model[key]) is not bool:
            raise ValueError(f"model.{key} must be a boolean")

    data = config["dataset"]
    _mapping_keys(data, "dataset", ("name", "input_size", "root", "manifest", "class_names",
                                   "num_classes", "batch_size", "train_samples", "val_samples",
                                   "test_samples", "validation_fraction", "horizontal_flip",
                                   "download", "mean", "std", "loss", "max_train_per_class",
                                   "max_val_per_class", "split_seed", "interpolation", "num_workers",
                                   "pin_memory", "persistent_workers", "input_height", "input_width",
                                   "input_channels", "horizontal_flip_probability"),
                  ("name", "num_classes", "batch_size"))
    name = data["name"]
    if name not in ("synthetic", "cifar10", "cifar100", "imagefolder", "medical", "isic2019", "brain_tumor"):
        raise ValueError(f"Unknown dataset: {name}")
    common = {"name", "input_size", "input_height", "input_width", "input_channels",
              "num_classes", "batch_size", "loss",
              "num_workers", "pin_memory", "persistent_workers"}
    image = {"root", "horizontal_flip", "horizontal_flip_probability", "mean", "std", "interpolation"}
    if name == "synthetic":
        allowed = common | {"train_samples", "val_samples", "test_samples"}
    elif name in ("cifar10", "cifar100"):
        allowed = common | image | {"validation_fraction", "split_seed", "download", "max_train_per_class",
                                    "max_val_per_class"}
    elif name == "imagefolder":
        allowed = common | image
    else:
        allowed = common | image | {"manifest", "class_names"}
    unused = set(data) - allowed
    if unused:
        raise ValueError(f"Unsupported settings for {name}: {sorted(unused)}")
    _integer(data["num_classes"], "dataset.num_classes", 2)
    _integer(data["batch_size"], "dataset.batch_size", 1)
    data.setdefault("num_workers", 0)
    data.setdefault("pin_memory", False)
    data.setdefault("persistent_workers", False)
    _integer(data["num_workers"], "dataset.num_workers", 0)
    if type(data["pin_memory"]) is not bool or type(data["persistent_workers"]) is not bool:
        raise ValueError("dataset pin_memory and persistent_workers must be booleans")
    if data["persistent_workers"]:
        raise ValueError("persistent_workers is unsupported by exact epoch recovery")
    data.setdefault("input_size", 224)
    if type(data["input_size"]) is not int or data["input_size"] != 224:
        raise ValueError("dataset.input_size must be 224")
    for key, expected in (("input_height", 224), ("input_width", 224), ("input_channels", 3)):
        data.setdefault(key, expected)
        if type(data[key]) is not int or data[key] != expected:
            raise ValueError(f"dataset.{key} must be {expected} for this search space")
    if name == "synthetic":
        for key, minimum in (("train_samples", 2), ("val_samples", 1)):
            if key not in data:
                raise ValueError(f"Missing dataset.{key}")
            _integer(data[key], f"dataset.{key}", minimum)
        if "test_samples" in data:
            _integer(data["test_samples"], "dataset.test_samples", 1)
    else:
        if not isinstance(data.get("root"), str) or not data["root"]:
            raise ValueError("dataset.root must be a nonempty string")
        data.setdefault("horizontal_flip", False)
        if type(data["horizontal_flip"]) is not bool:
            raise ValueError("dataset.horizontal_flip must be a boolean")
        if data["horizontal_flip"]:
            data.setdefault("horizontal_flip_probability", .5)
            _number(data["horizontal_flip_probability"], "dataset.horizontal_flip_probability",
                    minimum=0, maximum=1)
        elif "horizontal_flip_probability" in data:
            raise ValueError("dataset.horizontal_flip_probability requires horizontal_flip")
        means = {"cifar10": [0.4914, 0.4822, 0.4465], "cifar100": [0.5071, 0.4867, 0.4408]}
        stds = {"cifar10": [0.2470, 0.2435, 0.2616], "cifar100": [0.2675, 0.2565, 0.2761]}
        data.setdefault("mean", means.get(name, [0.485, 0.456, 0.406]))
        data.setdefault("std", stds.get(name, [0.229, 0.224, 0.225]))
        data.setdefault("interpolation", "bicubic" if name == "cifar10" else "bilinear")
        if data["interpolation"] not in ("bilinear", "bicubic"):
            raise ValueError("dataset.interpolation must be bilinear or bicubic")
        if name == "cifar10" and data["interpolation"] != "bicubic":
            raise ValueError("CIFAR-10 requires bicubic interpolation")
        for key in ("mean", "std"):
            if not isinstance(data[key], list) or len(data[key]) != 3:
                raise ValueError(f"dataset.{key} must contain three numbers")
            for value in data[key]:
                _number(value, f"dataset.{key}", positive=key == "std")
    if name in ("cifar10", "cifar100"):
        if data["num_classes"] != (10 if name == "cifar10" else 100):
            raise ValueError(f"{name} has a fixed class count")
        _number(data.get("validation_fraction"), "dataset.validation_fraction", positive=True)
        if data["validation_fraction"] >= 1:
            raise ValueError("dataset.validation_fraction must be less than one")
        data.setdefault("download", False)
        data.setdefault("split_seed", config["seed"])
        _integer(data["split_seed"], "dataset.split_seed", 0)
        if data["split_seed"] > 2**32 - 1:
            raise ValueError("dataset.split_seed exceeds the 32-bit seed range")
        if type(data["download"]) is not bool:
            raise ValueError("dataset.download must be a boolean")
        for key in ("max_train_per_class", "max_val_per_class"):
            if key in data:
                _integer(data[key], f"dataset.{key}", 1)
    if name in ("medical", "isic2019", "brain_tumor"):
        if not isinstance(data.get("manifest"), str) or not data["manifest"]:
            raise ValueError("dataset.manifest must be a nonempty string")
        names = data.get("class_names")
        if (not isinstance(names, list) or len(names) != data["num_classes"]
                or any(not isinstance(item, str) or not item for item in names)
                or len(set(names)) != len(names)):
            raise ValueError("dataset.class_names must contain unique class names")
    spec = data.setdefault("loss", {})
    _mapping_keys(spec, "dataset.loss", ("name", "class_weights", "gamma", "reduction", "label_smoothing"))
    spec.setdefault("name", "cross_entropy")
    loss_name = spec["name"]
    if loss_name not in ("cross_entropy", "focal"):
        raise ValueError(f"Unsupported loss: {loss_name}")
    spec.setdefault("reduction", "mean")
    if spec["reduction"] not in ("mean", "sum"):
        raise ValueError("dataset.loss.reduction must be mean or sum")
    if loss_name == "focal":
        spec.setdefault("gamma", 2.0)
        _number(spec["gamma"], "dataset.loss.gamma", minimum=0)
        if "label_smoothing" in spec:
            raise ValueError("dataset.loss.label_smoothing requires cross_entropy")
    elif "gamma" in spec:
        raise ValueError("dataset.loss.gamma requires focal loss")
    else:
        spec.setdefault("label_smoothing", 0.0)
        _number(spec["label_smoothing"], "dataset.loss.label_smoothing", minimum=0, maximum=1)

    training = config["training"]
    _mapping_keys(training, "training", ("epochs", "learning_rate", "weight_decay", "optimizer",
                                        "scheduler", "early_stopping_patience", "class_weights",
                                        "mixed_precision", "max_grad_norm", "validation_frequency",
                                        "early_stopping", "seed", "checkpoint_monitor"),
                  ("epochs", "learning_rate"))
    _integer(training["epochs"], "training.epochs", 1)
    training.setdefault("seed", config["seed"])
    _integer(training["seed"], "training.seed", 0)
    if training["seed"] > 2**32 - 1:
        raise ValueError("training.seed exceeds the 32-bit seed range")
    _number(training["learning_rate"], "training.learning_rate", positive=True)
    if ("checkpoint_monitor" in training
            and training["checkpoint_monitor"] not in ("validation_loss", "validation_macro_f1")):
        raise ValueError("Unsupported checkpoint monitor")
    training.setdefault("weight_decay", 0)
    _number(training["weight_decay"], "training.weight_decay", minimum=0)
    training.setdefault("mixed_precision", False)
    if type(training["mixed_precision"]) is not bool:
        raise ValueError("training.mixed_precision must be a boolean")
    if training["mixed_precision"] and not config["device"].startswith("cuda"):
        raise ValueError("training.mixed_precision requires CUDA")
    training.setdefault("max_grad_norm", None)
    if training["max_grad_norm"] is not None:
        _number(training["max_grad_norm"], "training.max_grad_norm", positive=True)
    optimizer = training.setdefault("optimizer", {"name": "adamw"})
    _mapping_keys(optimizer, "training.optimizer", ("name", "momentum"), ("name",))
    if optimizer["name"] not in ("adamw", "sgd"):
        raise ValueError("training.optimizer.name must be adamw or sgd")
    if optimizer["name"] == "sgd":
        optimizer.setdefault("momentum", 0.0)
        _number(optimizer["momentum"], "training.optimizer.momentum", minimum=0, maximum=1)
    elif "momentum" in optimizer:
        raise ValueError("training.optimizer.momentum requires SGD")
    scheduler = training.setdefault("scheduler", {"name": "none"})
    _mapping_keys(scheduler, "training.scheduler",
                  ("name", "monitor", "factor", "patience", "threshold", "min_lr"), ("name",))
    if scheduler["name"] == "none":
        if set(scheduler) != {"name"}:
            raise ValueError("A disabled scheduler accepts only its name")
    elif scheduler["name"] == "plateau":
        scheduler.setdefault("monitor", "validation_loss")
        if scheduler["monitor"] not in ("validation_loss", "validation_macro_f1"):
            raise ValueError("Unsupported scheduler monitor")
        scheduler.setdefault("factor", .1)
        scheduler.setdefault("patience", 10)
        scheduler.setdefault("threshold", .0001)
        scheduler.setdefault("min_lr", 0.0)
        _number(scheduler["factor"], "training.scheduler.factor", positive=True)
        if scheduler["factor"] >= 1:
            raise ValueError("training.scheduler.factor must be less than one")
        _integer(scheduler["patience"], "training.scheduler.patience", 0)
        _number(scheduler["threshold"], "training.scheduler.threshold", minimum=0)
        _number(scheduler["min_lr"], "training.scheduler.min_lr", minimum=0)
        if scheduler["min_lr"] > training["learning_rate"]:
            raise ValueError("training.scheduler.min_lr exceeds learning_rate")
    else:
        raise ValueError("training.scheduler.name must be none or plateau")
    training.setdefault("early_stopping_patience", None)
    if training["early_stopping_patience"] is not None:
        _integer(training["early_stopping_patience"], "training.early_stopping_patience", 1)
    training.setdefault("validation_frequency", 1)
    _integer(training["validation_frequency"], "training.validation_frequency", 1)
    if "early_stopping" in training:
        if training["early_stopping_patience"] is not None:
            raise ValueError("Configure early stopping in only one section")
        early = training["early_stopping"]
        _mapping_keys(early, "training.early_stopping",
                      ("enabled", "monitor", "mode", "patience", "min_delta"),
                      ("enabled",))
        if type(early["enabled"]) is not bool:
            raise ValueError("training.early_stopping.enabled must be a boolean")
        early.setdefault("monitor", "validation_macro_f1")
        if early["monitor"] not in ("validation_loss", "validation_macro_f1"):
            raise ValueError("Unsupported early stopping monitor")
        mode = "min" if early["monitor"] == "validation_loss" else "max"
        early.setdefault("mode", mode)
        if early["mode"] != mode:
            raise ValueError("Early stopping mode conflicts with monitor")
        early.setdefault("patience", 5)
        _integer(early["patience"], "training.early_stopping.patience", 1)
        early.setdefault("min_delta", 0.0)
        _number(early["min_delta"], "training.early_stopping.min_delta", minimum=0)
    if "class_weights" in training and "class_weights" in data.get("loss", {}):
        raise ValueError("class_weights must be configured in only one section")
    weights = data.get("loss", {}).get("class_weights", training.get("class_weights"))
    if weights is not None:
        if isinstance(weights, dict):
            _mapping_keys(weights, "class_weights", ("strategy", "beta", "normalization"), ("strategy", "beta"))
            if weights["strategy"] != "effective_number":
                raise ValueError("Unsupported class_weights strategy")
            _number(weights["beta"], "class_weights.beta", minimum=0)
            if weights["beta"] >= 1:
                raise ValueError("class_weights.beta must be less than one")
            weights.setdefault("normalization", "mean_one")
            if weights["normalization"] != "mean_one":
                raise ValueError("class_weights.normalization must be mean_one")
        elif weights != "balanced":
            if not isinstance(weights, list) or len(weights) != data["num_classes"]:
                raise ValueError("class_weights must be balanced or one value per class")
            for value in weights:
                _number(value, "class_weights", positive=True)

    search = config["search"]
    _mapping_keys(search, "search", ("algorithm", "population", "iterations", "seed", "latency_warmup",
                                    "latency_repeats", "latency_batch_size", "measure_latency",
                                    "tournament_size", "crossover_probability",
                                    "mutation_probability", "archive_size", "initial_population",
                                    "budget", "duplicate_policy", "early_stopping"),
                  ("algorithm", "population", "iterations"))
    algorithm = search["algorithm"]
    if algorithm not in ("random", "gwo", "pso", "evolution", "regularized_evolution", "nsga2"):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if algorithm in ("evolution", "regularized_evolution", "nsga2"):
        early = search.setdefault("early_stopping", {})
        _mapping_keys(early, "search.early_stopping",
                      ("enabled", "min_iterations", "patience", "min_delta"))
        early.setdefault("enabled", True)
        early.setdefault("min_iterations", 10)
        early.setdefault("patience", 6)
        early.setdefault("min_delta", 0.001)
        if type(early["enabled"]) is not bool:
            raise ValueError("search.early_stopping.enabled must be a boolean")
        _integer(early["min_iterations"], "search.early_stopping.min_iterations", 1)
        _integer(early["patience"], "search.early_stopping.patience", 1)
        _number(early["min_delta"], "search.early_stopping.min_delta", minimum=0)
    elif "early_stopping" in search:
        raise ValueError("search.early_stopping is supported only by Evolution and NSGA-II")
    _integer(search["population"], "search.population", 2 if algorithm == "nsga2" else 1)
    _integer(search["iterations"], "search.iterations", 1)
    search.setdefault("seed", config["seed"])
    _integer(search["seed"], "search.seed", 0)
    if search["seed"] > 2**32 - 1:
        raise ValueError("search.seed exceeds the 32-bit seed range")
    search.setdefault("latency_warmup", 3)
    search.setdefault("latency_repeats", 10)
    search.setdefault("latency_batch_size", 1)
    search.setdefault("measure_latency", True)
    _integer(search["latency_warmup"], "search.latency_warmup", 0)
    _integer(search["latency_repeats"], "search.latency_repeats", 1)
    _integer(search["latency_batch_size"], "search.latency_batch_size", 1)
    if type(search["measure_latency"]) is not bool:
        raise ValueError("search.measure_latency must be a boolean")
    if algorithm in ("evolution", "regularized_evolution"):
        search.setdefault("tournament_size", 3)
        _integer(search["tournament_size"], "search.tournament_size", 1)
        search.setdefault("mutation_probability", 1.0)
        _number(search["mutation_probability"], "search.mutation_probability", minimum=0, maximum=1)
    elif "tournament_size" in search:
        raise ValueError("search.tournament_size is only supported by evolution")
    if algorithm == "nsga2":
        search.setdefault("crossover_probability", 1.0)
        search.setdefault("mutation_probability", .2)
        search.setdefault("archive_size", 100)
        _integer(search["archive_size"], "search.archive_size", 1)
        for key in ("crossover_probability", "mutation_probability"):
            _number(search[key], f"search.{key}", minimum=0, maximum=1)
    elif "crossover_probability" in search or ("mutation_probability" in search
                                                 and algorithm not in ("evolution", "regularized_evolution")):
        raise ValueError("Crossover is only supported by nsga2; mutation requires evolution or nsga2")
    if algorithm != "nsga2" and "archive_size" in search:
        raise ValueError("search.archive_size is only supported by nsga2")
    choices = resolve_choices(config.get("search_space"))
    if config.get("search_space") is not None and algorithm not in ("evolution", "regularized_evolution", "nsga2"):
        raise ValueError("Configurable search spaces require evolution or nsga2")
    if algorithm in ("evolution", "regularized_evolution", "nsga2"):
        search.setdefault("initial_population", search["population"])
        _integer(search["initial_population"], "search.initial_population", 2 if algorithm == "nsga2" else 1)
        maximum = search["initial_population"] + search["population"] * (search["iterations"] - 1)
        search.setdefault("budget", maximum)
        _integer(search["budget"], "search.budget", search["initial_population"])
        if search["budget"] > maximum:
            raise ValueError("search.budget exceeds the iteration limit")
        search.setdefault("duplicate_policy", "reuse")
        if search["duplicate_policy"] not in ("reuse", "resample"):
            raise ValueError("search.duplicate_policy must be reuse or resample")
        if search["duplicate_policy"] == "resample" and search["budget"] > math.prod(map(len, choices)):
            raise ValueError("Unique proposal budget exceeds the search space")
    elif any(key in search for key in ("initial_population", "budget", "duplicate_policy")):
        raise ValueError("Proposal budget options require evolution or nsga2")

    fitness = config["fitness"]
    _mapping_keys(fitness, "fitness", ("mode", "normalization", "directions", "weights",
                                       "bounds", "pareto_reference"), ("bounds",))
    expected_mode = "multiobjective" if algorithm == "nsga2" else "weighted"
    fitness.setdefault("mode", expected_mode)
    if fitness["mode"] != expected_mode:
        raise ValueError(f"{algorithm} requires fitness.mode={expected_mode}")
    fitness.setdefault("normalization", "fixed_reference")
    if fitness["normalization"] != "fixed_reference":
        raise ValueError("fitness.normalization must be fixed_reference")
    directions = {"macro_f1": "maximize", "loss": "minimize", "parameters": "minimize", "flops": "minimize"}
    fitness.setdefault("directions", directions)
    if fitness["directions"] != directions:
        raise ValueError("fitness.directions must match the four NAS objectives")
    default_weights = (EVOLUTION_WEIGHTS if algorithm in ("evolution", "regularized_evolution")
                       else DEFAULT_WEIGHTS)
    fitness.setdefault("weights", dict(default_weights))
    _mapping_keys(fitness["weights"], "fitness.weights", NAMES, NAMES)
    _mapping_keys(fitness["bounds"], "fitness.bounds", NAMES, NAMES)
    for name in NAMES:
        _number(fitness["weights"][name], f"fitness.weights.{name}", minimum=0)
        bounds = fitness["bounds"][name]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"fitness.bounds.{name} must contain two numbers")
        for value in bounds:
            _number(value, f"fitness.bounds.{name}")
        if bounds[0] >= bounds[1]:
            raise ValueError(f"fitness.bounds.{name} must increase")
    weighted_fitness(dict(macro_f1=.5, loss=1, parameters=1, flops=1),
                     fitness["bounds"], fitness["weights"])
    fitness.setdefault("pareto_reference", [1, 1, 1, 1])
    reference = fitness["pareto_reference"]
    if not isinstance(reference, list) or len(reference) != len(NAMES):
        raise ValueError("fitness.pareto_reference must contain four numbers")
    for item in reference:
        _number(item, "fitness.pareto_reference")

    cache = config.setdefault("cache", {})
    _mapping_keys(cache, "cache", ("enabled", "directory", "validate", "lock_timeout"))
    cache.setdefault("enabled", True)
    cache.setdefault("validate", True)
    cache.setdefault("lock_timeout", 3600)
    for key in ("enabled", "validate"):
        if type(cache[key]) is not bool:
            raise ValueError(f"cache.{key} must be a boolean")
    if "directory" in cache and (not isinstance(cache["directory"], str) or not cache["directory"]):
        raise ValueError("cache.directory must be a nonempty string")
    _number(cache["lock_timeout"], "cache.lock_timeout", positive=True)
    checkpoint = config.setdefault("checkpoint", {})
    _mapping_keys(checkpoint, "checkpoint",
                  ("retention", "archive_every_epochs", "archive_every_candidates",
                   "archive_every_generations", "archive_interval_seconds"))
    checkpoint.setdefault("retention", 2)
    _integer(checkpoint["retention"], "checkpoint.retention", 2)
    for key in ("archive_every_epochs", "archive_every_candidates", "archive_every_generations"):
        checkpoint.setdefault(key, 1)
        _integer(checkpoint[key], f"checkpoint.{key}", 1)
    checkpoint.setdefault("archive_interval_seconds", None)
    if checkpoint["archive_interval_seconds"] is not None:
        _number(checkpoint["archive_interval_seconds"], "checkpoint.archive_interval_seconds", positive=True)
    return config
