"""Summarize paired search experiments without using test metrics."""

import json
from pathlib import Path
from statistics import mean, pstdev

import yaml

from .medical import digest
from .optimization.pareto import front_quality


def compare(paths):
    if len(paths) < 2:
        raise ValueError("At least two experiments are required")
    groups = {}
    algorithm_settings = {}
    baseline = None
    data_by_seed = {}
    proposals_by_seed = {}
    for path in map(Path, paths):
        state = json.loads((path / "experiment.json").read_text(encoding="utf-8"))
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        if state["status"] != "completed":
            raise ValueError(f"Experiment is not completed: {path}")
        if state.get("config_sha256") != digest(path / "config.yaml").hex():
            raise ValueError(f"Experiment configuration is missing its fingerprint or has changed: {path}")
        algorithm = config["search"].pop("algorithm")
        config.pop("experiment", None)
        config["fitness"].pop("mode", None)
        settings = {key: config["search"].pop(key) for key in
                    ("tournament_size", "crossover_probability", "mutation_probability", "archive_size",
                     "initial_population")
                    if key in config["search"]}
        if algorithm in algorithm_settings and algorithm_settings[algorithm] != settings:
            raise ValueError(f"Algorithm settings differ for {algorithm}")
        algorithm_settings[algorithm] = settings
        seed = config.pop("seed")
        if config["dataset"].get("split_seed") == seed:
            config["dataset"].pop("split_seed")
        if config["search"].get("seed") == seed:
            config["search"].pop("seed")
        if config.get("training", {}).get("seed") == seed:
            config["training"].pop("seed")
        fingerprint = state.get("data_fingerprint")
        if not fingerprint:
            raise ValueError(f"Experiment lacks a search-data fingerprint: {path}")
        if seed in data_by_seed and data_by_seed[seed] != fingerprint:
            raise ValueError(f"Search data or split differs for seed {seed}")
        data_by_seed[seed] = fingerprint
        proposals = summary.get("evaluations")
        if type(proposals) is not int or proposals < 1:
            raise ValueError(f"Experiment lacks a valid proposal count: {path}")
        if seed in proposals_by_seed and proposals_by_seed[seed] != proposals:
            raise ValueError(f"Actual proposal budget differs for seed {seed}")
        proposals_by_seed[seed] = proposals
        comparable = (config, state["environment"], state["search_space_version"],
                      state.get("model_implementation_version"),
                      state.get("flops_model_version"))
        if baseline is None:
            baseline = comparable
        elif comparable != baseline:
            raise ValueError("Experiment settings, environment or search space differ")
        runs = groups.setdefault(algorithm, {})
        if seed in runs:
            raise ValueError(f"Repeated seed {seed} for {algorithm}")
        reference = config["fitness"].get("pareto_reference", [1, 1, 1, 1])
        quality = front_quality(summary["pareto_objectives"], config["fitness"]["bounds"], reference)
        runs[seed] = {"experiment": str(path), "summary": summary,
                      "pareto_quality": quality, "search_seconds": state["duration_seconds"]}
    if len(groups) < 2:
        raise ValueError("At least two different algorithms are required")
    seed_sets = [set(runs) for runs in groups.values()]
    if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        raise ValueError("Every algorithm must have the same seed set")
    aggregate = {}
    for algorithm, runs in groups.items():
        aggregate[algorithm] = {}
        for key in ("best_macro_f1", "best_loss", "min_parameters", "min_flops",
                    "total_training_seconds", "total_training_epochs", "unique_genomes"):
            values = [run["summary"][key] for run in runs.values()]
            aggregate[algorithm][key] = {"mean": mean(values), "std": pstdev(values)}
        counts = [len(run["summary"]["pareto_run_ids"]) for run in runs.values()]
        aggregate[algorithm]["pareto_proposal_count"] = {"mean": mean(counts), "std": pstdev(counts)}
        for key in ("hypervolume", "unique_objective_points", "mean_nearest_neighbor_distance",
                    "outside_reference_count"):
            values = [run["pareto_quality"][key] for run in runs.values()]
            aggregate[algorithm][key] = {"mean": mean(values), "std": pstdev(values)}
        times = [run["search_seconds"] for run in runs.values()]
        aggregate[algorithm]["search_seconds"] = {"mean": mean(times), "std": pstdev(times)}
    return {"seeds": sorted(seed_sets[0]), "experiments": groups, "aggregate": aggregate,
            "note": "Proposal counts include duplicates. Hypervolume uses fixed normalized bounds and the recorded reference."}
