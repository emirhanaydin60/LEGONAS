"""Resumable, train-only orchestration for the extended CIFAR-10 campaign."""

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import logging
import math
import shutil
import statistics
import subprocess
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

import yaml
import psutil

from .cache import file_hash, fingerprint
from .config import load_config, resolve_config
from .experiment import run_search, write_json
from .optimization.fitness import objectives, pareto_indices
from .search_space import SEARCH_SPACE_VERSION, resolve_choices


LOG = logging.getLogger(__name__)
TRAIN_FILES = tuple(f"data_batch_{index}" for index in range(1, 6)) + ("batches.meta",)
RESOURCE_FIELDS = (
    "timestamp_utc", "cpu_percent", "process_cpu_percent", "ram_total_bytes",
    "ram_available_bytes", "ram_percent", "process_rss_bytes", "gpu_status",
    "gpu_name", "gpu_memory_used_mib", "gpu_memory_free_mib", "gpu_temperature_c",
    "gpu_utilization_percent", "other_compute_process_count",
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def verify_train_only_manifest(dataset):
    if dataset.get("name") != "cifar10" or dataset.get("download") is not False:
        raise ValueError("The campaign requires CIFAR-10 with download disabled")
    root = Path(dataset["root"]).resolve()
    manifest_path = root / "TRAIN_ONLY_MANIFEST.json"
    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if tuple(manifest.get("authorized_filenames", ())) != TRAIN_FILES:
        raise ValueError("CIFAR-10 manifest does not authorize exactly the train-only files")
    directory = root / "cifar-10-batches-py"
    files = manifest.get("files", {})
    verified = {}
    for name in TRAIN_FILES:
        path = (directory / name).resolve()
        if path.parent != directory.resolve() or not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"Authorized CIFAR-10 training file is missing or invalid: {name}")
        expected = files.get(name, {}).get("sha256")
        actual = file_hash(path)
        if not isinstance(expected, str) or actual != expected:
            raise ValueError(f"CIFAR-10 training file hash mismatch: {name}")
        verified[name] = {"size_bytes": path.stat().st_size, "sha256": actual}
    return {"manifest": str(manifest_path), "files": verified,
            "train_only": True, "download": False}


def campaign_plan(config_path):
    raw = load_config(config_path)
    campaign = raw.pop("campaign", None)
    if not isinstance(campaign, dict):
        raise ValueError("campaign settings are required")
    required = {"algorithms", "seeds", "target_proposals_per_run",
                "time_budget_hours", "baseline_seconds_per_epoch"}
    if set(campaign) != required:
        raise ValueError(f"campaign settings must be exactly {sorted(required)}")
    algorithms = campaign["algorithms"]
    seeds = campaign["seeds"]
    if (not isinstance(algorithms, list) or not algorithms
            or any(name not in ("evolution", "nsga2") for name in algorithms)
            or len(algorithms) != len(set(algorithms))):
        raise ValueError("campaign.algorithms must be unique Evolution/NSGA-II names")
    if (not isinstance(seeds, list) or not seeds
            or any(isinstance(seed, bool) or not isinstance(seed, int)
                   or not 0 <= seed <= 2**32 - 1 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("campaign.seeds must be unique unsigned 32-bit integers")
    target = campaign["target_proposals_per_run"]
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        raise ValueError("target_proposals_per_run must be a positive integer")
    if campaign["time_budget_hours"] != 72:
        raise ValueError("The configured campaign time target must remain 72 hours")
    baseline = campaign["baseline_seconds_per_epoch"]
    if isinstance(baseline, bool) or not isinstance(baseline, (int, float)) or baseline <= 0:
        raise ValueError("baseline_seconds_per_epoch must be positive")

    choices = resolve_choices(raw.get("search_space"))
    if len(choices[0]) * math.prod(map(len, choices[1:])) != 524_288:
        raise ValueError("The configured search space is not the expected 524,288 architectures")
    plans = []
    for algorithm in algorithms:
        for seed in seeds:
            config = copy.deepcopy(raw)
            config["seed"] = seed
            config["training"]["seed"] = seed
            config["search"]["seed"] = seed
            config["search"]["algorithm"] = algorithm
            if algorithm == "evolution":
                config["search"].pop("crossover_probability", None)
                config["search"].pop("archive_size", None)
            config["fitness"]["mode"] = "multiobjective" if algorithm == "nsga2" else "weighted"
            config.setdefault("experiment", {})["study_id"] = f"{algorithm}-seed-{seed}"
            resolved = resolve_config(config)
            proposals = (resolved["search"]["initial_population"]
                         + resolved["search"]["population"] * (resolved["search"]["iterations"] - 1))
            if proposals != target or resolved["search"]["budget"] != target:
                raise ValueError(f"{algorithm} seed {seed} resolves to {proposals} proposals, not {target}")
            plans.append({"algorithm": algorithm, "seed": seed,
                          "expected_proposals": proposals, "config": resolved})
    return {"campaign": campaign, "runs": plans, "architecture_count": 524_288}


def _gpu_snapshot():
    if not shutil.which("nvidia-smi"):
        return {"available": False}
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,temperature.gpu,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False)
    process_query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=False)
    return {"available": query.returncode == 0,
            "gpu": query.stdout.strip(), "error": query.stderr.strip() or None,
            "other_compute_process_count": (len([line for line in process_query.stdout.splitlines()
                                                 if line.strip()])
                                            if process_query.returncode == 0 else None)}


class ResourceMonitor:
    def __init__(self, root, interval_seconds=60):
        if interval_seconds <= 0:
            raise ValueError("Resource sampling interval must be positive")
        self.path = Path(root) / "logs" / "system_resources.csv"
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None
        self.process = psutil.Process()

    def _sample(self):
        memory = psutil.virtual_memory()
        gpu = {"gpu_status": "unavailable"}
        if shutil.which("nvidia-smi"):
            query = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,temperature.gpu,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False, timeout=10)
            if query.returncode != 0:
                raise RuntimeError(f"nvidia-smi telemetry failed: {query.stderr.strip()}")
            parts = [item.strip() for item in query.stdout.strip().split(",")]
            if len(parts) != 5:
                raise RuntimeError(f"Unexpected nvidia-smi telemetry row: {query.stdout.strip()}")
            processes = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True, text=True, check=False, timeout=10)
            if processes.returncode != 0:
                raise RuntimeError(f"nvidia-smi process telemetry failed: {processes.stderr.strip()}")
            gpu = {
                "gpu_status": "measured", "gpu_name": parts[0],
                "gpu_memory_used_mib": parts[1], "gpu_memory_free_mib": parts[2],
                "gpu_temperature_c": parts[3], "gpu_utilization_percent": parts[4],
                "other_compute_process_count": len(
                    [line for line in processes.stdout.splitlines() if line.strip()]),
            }
        row = {
            "timestamp_utc": _now(), "cpu_percent": psutil.cpu_percent(interval=None),
            "process_cpu_percent": self.process.cpu_percent(interval=None),
            "ram_total_bytes": memory.total, "ram_available_bytes": memory.available,
            "ram_percent": memory.percent, "process_rss_bytes": self.process.memory_info().rss,
            **gpu,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=RESOURCE_FIELDS)
            if needs_header:
                writer.writeheader()
            writer.writerow(row)

    def _run(self):
        while not self.stop_event.wait(self.interval_seconds):
            try:
                self._sample()
            except Exception as exc:
                self.error = exc
                self.stop_event.set()

    def __enter__(self):
        self._sample()
        self.thread = threading.Thread(target=self._run, name="nas-resource-monitor",
                                       daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback_value):
        self.stop_event.set()
        self.thread.join()
        if self.error is not None:
            if exc_value is not None:
                LOG.error("Resource telemetry also failed during a campaign error: %s", self.error)
            else:
                raise RuntimeError("Campaign resource monitoring failed") from self.error
        elif exc_value is None:
            self._sample()
        return False


def _existing_experiment(study_path):
    for path in sorted(study_path.glob("experiment_*"), reverse=True):
        state_path = path / "experiment.json"
        if state_path.is_file():
            with state_path.open(encoding="utf-8") as file:
                state = json.load(file)
            return path, state
    return None, None


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _append_event(root, payload):
    log_path = Path(root) / "logs" / "campaign_events.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"timestamp": _now(), **payload}, sort_keys=True) + "\n")


def build_campaign_reports(root, status):
    root = Path(root)
    candidates, run_rows = [], []
    split_fingerprints, config_fingerprints, model_versions = set(), set(), set()
    for campaign_run in status["runs"]:
        experiment_path = campaign_run.get("experiment_path")
        if not experiment_path:
            continue
        experiment = Path(experiment_path)
        state_path = experiment / "experiment.json"
        summary_path = experiment / "summary.json"
        if not state_path.is_file():
            continue
        with state_path.open(encoding="utf-8") as file:
            state = json.load(file)
        if state.get("data_fingerprint"):
            split_fingerprints.add(state["data_fingerprint"])
        if state.get("config_sha256"):
            config_fingerprints.add(state["config_sha256"])
        if state.get("model_implementation_version"):
            model_versions.add(state["model_implementation_version"])
        summary = {}
        if summary_path.is_file():
            with summary_path.open(encoding="utf-8") as file:
                summary = json.load(file)
        run_rows.append({
            "algorithm": campaign_run["algorithm"], "search_seed": campaign_run["seed"],
            "status": state.get("status", campaign_run["status"]),
            "proposals": summary.get("evaluations", 0),
            "configured_max_iterations": summary.get("configured_max_iterations"),
            "completed_iterations": summary.get("completed_iterations"),
            "configured_population_size": summary.get("configured_population_size"),
            "early_stopping_enabled": summary.get("early_stopping_enabled"),
            "early_stopping_triggered": summary.get("early_stopping_triggered"),
            "early_stopping_patience": summary.get("early_stopping_patience"),
            "early_stopping_min_iterations": summary.get("early_stopping_min_iterations"),
            "early_stopping_min_delta": summary.get("early_stopping_min_delta"),
            "best_macro_f1": summary.get("best_macro_f1"),
            "best_hypervolume": summary.get("best_hypervolume"),
            "hypervolume_reference_point": summary.get("hypervolume_reference_point"),
            "hypervolume_outside_reference_count":
                summary.get("hypervolume_outside_reference_count"),
            "hypervolume_outside_reference_count_total":
                summary.get("hypervolume_outside_reference_count_total"),
            "stop_reason": summary.get("stop_reason"),
            "training_runs": summary.get("training_runs", 0),
            "cache_hits": summary.get("cache_hits", 0),
            "total_training_epochs": summary.get("total_training_epochs", 0),
            "total_training_seconds": summary.get("total_training_seconds", 0),
            "wall_seconds": state.get("duration_seconds", 0),
            "average_candidate_epochs": summary.get("average_candidate_epochs"),
            "average_candidate_evaluation_seconds":
                summary.get("average_candidate_evaluation_seconds"),
            "estimated_runtime_at_max_iterations_seconds":
                summary.get("estimated_runtime_at_max_iterations_seconds"),
            "estimated_time_saved_seconds": summary.get("estimated_time_saved_seconds"),
            "best_loss": summary.get("best_loss"),
            "min_parameters": summary.get("min_parameters"),
            "min_flops": summary.get("min_flops"),
            "experiment_path": str(experiment),
        })
        results_path = experiment / "results.csv"
        if not results_path.is_file():
            continue
        with results_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                row["experiment_path"] = str(experiment)
                for key in ("search_seed", "training_seed", "best_epoch", "stopping_epoch",
                            "total_epochs", "parameters", "training_parameters",
                            "inference_parameters", "flops", "peak_gpu_allocated_bytes",
                            "peak_gpu_reserved_bytes"):
                    if row.get(key) not in (None, ""):
                        row[key] = int(row[key])
                for key in ("macro_f1", "accuracy", "balanced_accuracy", "loss",
                            "training_duration_seconds", "evaluation_seconds",
                            "latency_mean_ms", "latency_std_ms"):
                    if row.get(key) not in (None, ""):
                        row[key] = float(row[key])
                candidates.append(row)

    fields = [
        "algorithm", "search_seed", "training_seed", "architecture_id", "evaluation_id",
        "stem", "stage1", "stage2", "stage3", "stage4", "macro_f1", "accuracy",
        "balanced_accuracy", "loss", "parameters", "training_parameters",
        "inference_parameters", "flops", "best_epoch", "stopping_epoch", "total_epochs",
        "training_duration_seconds", "evaluation_seconds", "latency_mean_ms", "latency_std_ms",
        "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "cache_hit",
        "experiment_path",
    ]
    analysis = root / "analysis"
    reports = root / "reports"
    _write_csv(analysis / "candidate_summary.csv", candidates, fields)
    _write_csv(analysis / "run_summary.csv", run_rows, [
        "algorithm", "search_seed", "status", "proposals", "training_runs", "cache_hits",
        "configured_max_iterations", "completed_iterations", "configured_population_size",
        "early_stopping_enabled", "early_stopping_triggered", "early_stopping_patience",
        "early_stopping_min_iterations", "early_stopping_min_delta", "best_macro_f1",
        "best_hypervolume", "hypervolume_reference_point",
        "hypervolume_outside_reference_count", "hypervolume_outside_reference_count_total",
        "stop_reason",
        "total_training_epochs", "total_training_seconds", "wall_seconds",
        "average_candidate_epochs", "average_candidate_evaluation_seconds",
        "estimated_runtime_at_max_iterations_seconds", "estimated_time_saved_seconds",
        "best_loss", "min_parameters", "min_flops", "experiment_path",
    ])
    _write_csv(analysis / "training_duration.csv", candidates, [
        "algorithm", "search_seed", "run_id", "architecture_id", "evaluation_id",
        "best_epoch", "stopping_epoch", "total_epochs", "training_duration_seconds",
        "cache_hit",
    ])
    _write_csv(analysis / "resource_usage.csv", candidates, [
        "algorithm", "search_seed", "run_id", "architecture_id", "evaluation_id",
        "latency_mean_ms", "latency_std_ms", "peak_gpu_allocated_bytes",
        "peak_gpu_reserved_bytes", "experiment_path",
    ])

    nsga_candidates = [row for row in candidates if row["algorithm"] == "nsga2"]
    pareto_rows = []
    if nsga_candidates:
        vectors = [objectives({"macro_f1": row["macro_f1"], "loss": row["loss"],
                               "parameters": row["parameters"], "flops": row["flops"]})
                   for row in nsga_candidates]
        for index in pareto_indices(vectors):
            pareto_rows.append({**nsga_candidates[index],
                                "objective_macro_f1": vectors[index][0],
                                "objective_loss": vectors[index][1],
                                "objective_parameters": vectors[index][2],
                                "objective_flops": vectors[index][3]})
    _write_csv(analysis / "pareto_front.csv", pareto_rows,
               fields + ["objective_macro_f1", "objective_loss",
                         "objective_parameters", "objective_flops"])

    frequencies = Counter()
    for row in candidates:
        for position in ("stem", "stage1", "stage2", "stage3", "stage4"):
            frequencies[(position, row[position])] += 1
    frequency_rows = [{"position": position, "family": family, "count": count,
                       "fraction": count / max(1, len(candidates))}
                      for (position, family), count in sorted(frequencies.items())]
    _write_csv(analysis / "architecture_frequency.csv", frequency_rows,
               ["position", "family", "count", "fraction"])

    by_seed = {}
    for row in candidates:
        key = (row["algorithm"], row["search_seed"])
        by_seed.setdefault(key, []).append(row)
    seed_best = []
    for (algorithm, seed), rows in sorted(by_seed.items()):
        best_f1 = max(rows, key=lambda row: row["macro_f1"])
        best_loss = min(rows, key=lambda row: row["loss"])
        seed_best.append({
            "algorithm": algorithm, "seed": seed,
            "best_macro_f1": best_f1["macro_f1"], "best_f1_genome": "/".join(
                best_f1[name] for name in ("stem", "stage1", "stage2", "stage3", "stage4")),
            "best_loss": best_loss["loss"], "best_loss_genome": "/".join(
                best_loss[name] for name in ("stem", "stage1", "stage2", "stage3", "stage4")),
            "proposals": len(rows),
        })

    def across_seeds(algorithm, field):
        values = [row[field] for row in seed_best if row["algorithm"] == algorithm]
        if not values:
            return None
        return {"mean": statistics.fmean(values),
                "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                "min": min(values), "max": max(values), "seeds": len(values)}

    completed = sum(row.get("status") == "completed" for row in run_rows)
    proposals = sum(int(row.get("proposals", 0)) for row in run_rows)
    expected_proposals = sum(
        int(item.get("expected_proposals", 0)) for item in status["runs"])
    training_runs = sum(int(row.get("training_runs", 0)) for row in run_rows)
    failures = sum(row.get("status") == "failed" for row in status["runs"])
    status["completed_runs"] = completed
    status["proposals_completed"] = proposals
    status["expected_proposals"] = expected_proposals
    status["training_runs_completed"] = training_runs
    status["failed_runs"] = failures
    write_json(root / "campaign_status.json", status)

    reports.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CIFAR-10 extended NAS campaign report", "",
        f"Campaign status: **{status['status']}**. Completed runs: "
        f"{completed}/{len(status['runs'])}; "
        f"completed proposals: {proposals}/{expected_proposals}; "
        f"completed training runs: {training_runs}.",
        "", "All selection metrics use training/validation data only. This report "
        "does not include official test-partition metrics.", "",
        "| Algorithm | Seed | Proposals | Iterations | Stop reason | Best validation Macro-F1 | "
        "Best validation loss | Best HV |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    run_lookup = {(row["algorithm"], row["search_seed"]): row for row in run_rows}
    for item in seed_best:
        run = run_lookup[(item["algorithm"], item["seed"])]
        lines.append(
            f"| {item['algorithm']} | {item['seed']} | {item['proposals']} | "
            f"{run.get('completed_iterations', 0)}/{run.get('configured_max_iterations', 0)} | "
            f"{run.get('stop_reason') or 'incomplete'} | {item['best_macro_f1']:.6f} | "
            f"{item['best_loss']:.6f} | "
            f"{run.get('best_hypervolume') if run.get('best_hypervolume') is not None else '-'} |")
    lines.extend(["", "## Across-seed descriptive summaries", "",
                  "| Algorithm | Metric | Mean | Std dev | Min | Max | Seeds |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for algorithm in ("evolution", "nsga2"):
        for field in ("best_macro_f1", "best_loss"):
            values = across_seeds(algorithm, field)
            if values:
                lines.append(
                    f"| {algorithm} | {field} | {values['mean']:.6f} | {values['std']:.6f} | "
                    f"{values['min']:.6f} | {values['max']:.6f} | {values['seeds']} |")
    lines.extend([
        "",
        "| Algorithm | Seed | Mean candidate epochs | Mean evaluation seconds | "
        "Max-iteration runtime estimate (seconds) | Estimated seconds saved |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {row['algorithm']} | {row['search_seed']} | "
            f"{row.get('average_candidate_epochs') if row.get('average_candidate_epochs') is not None else '-'} | "
            f"{row.get('average_candidate_evaluation_seconds') if row.get('average_candidate_evaluation_seconds') is not None else '-'} | "
            f"{row.get('estimated_runtime_at_max_iterations_seconds') if row.get('estimated_runtime_at_max_iterations_seconds') is not None else '-'} | "
            f"{row.get('estimated_time_saved_seconds') if row.get('estimated_time_saved_seconds') is not None else '-'} |"
            for row in run_rows
        ],
        "",
        "", f"NSGA-II pooled nondominated points: {len(pareto_rows)}.",
        "No superiority or statistical-significance claim is made; summaries are descriptive.",
        "", f"Estimated full-epoch budget: {status.get('estimated_full_epoch_hours', 0):.1f} hours.",
        "The estimate uses the recorded prior per-epoch baseline and does not model "
        "early stopping, cache hits, contention, or architecture-specific speed.",
        "",
    ])
    (reports / "final_report.md").write_text("\n".join(lines), encoding="utf-8")
    (reports / "executive_summary.md").write_text(
        "\n".join(lines[:4] + ["", f"Pareto front size: {len(pareto_rows)}.", ""]),
        encoding="utf-8")
    family_means = []
    for position in ("stem", "stage1", "stage2", "stage3", "stage4"):
        for family in sorted({row[position] for row in candidates}):
            rows = [row for row in candidates if row[position] == family]
            family_means.append(
                f"| {position} | {family} | {len(rows)} | "
                f"{statistics.fmean(row['macro_f1'] for row in rows):.6f} | "
                f"{statistics.fmean(row['parameters'] for row in rows):.0f} | "
                f"{statistics.fmean(row['flops'] for row in rows):.0f} |")
    architecture_report = [
        "# Architecture analysis", "",
        "Family frequencies count proposal genomes, including duplicate proposals. "
        "Per-family mean metrics are descriptive and not causal estimates.", "",
        "| Position | Family | Count | Mean validation Macro-F1 | Mean parameters | Mean FLOPs |",
        "|---|---|---:|---:|---:|---:|",
        *family_means, "",
        "Counts and per-position fractions are in `../analysis/architecture_frequency.csv`.",
    ]
    (reports / "architecture_analysis.md").write_text(
        "\n".join(architecture_report) + "\n", encoding="utf-8")
    reproducibility = [
        "# Reproducibility report", "",
        f"- Search-space version: `{SEARCH_SPACE_VERSION}`.",
        f"- Model implementation versions observed: `{sorted(model_versions)}`.",
        f"- Campaign configuration fingerprint: `{status['config_fingerprint']}`.",
        f"- Train-only dataset manifest: `{(root / 'experiment_manifest.json').as_posix()}`.",
        f"- Distinct data/split fingerprints observed: {len(split_fingerprints)}.",
        f"- Distinct resolved experiment configuration hashes: {len(config_fingerprints)}.",
        f"- GPU preflight: {status.get('resource_preflight', {}).get('gpu', 'unavailable')}.",
        f"- Other compute process count at preflight: "
        f"{status.get('resource_preflight', {}).get('other_compute_process_count')}.",
        "- `download: false`; official test partitions are not opened for search.",
        "- Exact run configurations, checkpoints, journals, histories and cache records "
        "are retained in each run directory.",
        "",
    ]
    campaign_config_path = root / "experiment_config.yaml"
    if campaign_config_path.is_file():
        with campaign_config_path.open(encoding="utf-8") as file:
            campaign_config = yaml.safe_load(file)
        search_config = campaign_config["search"]
        reproducibility[1:1] = [
            f"- Configured population / max iterations / proposals: "
            f"{search_config['population']} / {search_config['iterations']} / "
            f"{search_config['budget']}.",
            f"- NAS early stopping: {search_config['early_stopping']}.",
            f"- Fixed hypervolume reference point: "
            f"{campaign_config['fitness']['pareto_reference']}.",
        ]
    (reports / "reproducibility_report.md").write_text(
        "\n".join(reproducibility), encoding="utf-8")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    return {"candidate_count": len(candidates), "pareto_count": len(pareto_rows),
            "completed_runs": completed, "proposals_completed": proposals}


def run_extended_campaign(config_path, output_root="experiments/cifar10_extended_nas"):
    plan = campaign_plan(config_path)
    raw = load_config(config_path)
    data_verification = verify_train_only_manifest(raw["dataset"])
    root = Path(output_root).resolve()
    status_path = root / "campaign_status.json"
    manifest_path = root / "experiment_manifest.json"
    config_path_copy = root / "experiment_config.yaml"
    config_hash = fingerprint(raw)
    if root.exists() and any(root.iterdir()) and not status_path.is_file():
        raise FileExistsError(f"Refusing to overwrite an existing campaign directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if status_path.is_file():
        with status_path.open(encoding="utf-8") as file:
            status = json.load(file)
        if status.get("config_fingerprint") != config_hash:
            raise ValueError("Existing campaign configuration differs; refusing to reuse its output directory")
    else:
        with config_path_copy.open("w", encoding="utf-8") as file:
            yaml.safe_dump(raw, file, sort_keys=False)
        write_json(manifest_path, {
            "campaign_config_fingerprint": config_hash,
            "search_space_version": SEARCH_SPACE_VERSION,
            "architecture_count": plan["architecture_count"],
            "expected_proposals": sum(item["expected_proposals"] for item in plan["runs"]),
            "dataset_verification": data_verification,
            "test_partition_accessed": False,
            "created_at": _now(),
        })
        status = {
            "config_fingerprint": config_hash,
            "status": "running",
            "created_at": _now(),
            "resource_preflight": _gpu_snapshot(),
            "estimated_full_epoch_hours": (
                len(plan["runs"]) * plan["campaign"]["target_proposals_per_run"]
                * raw["training"]["epochs"] * plan["campaign"]["baseline_seconds_per_epoch"] / 3600),
            "runs": [{"algorithm": item["algorithm"], "seed": item["seed"],
                      "expected_proposals": item["expected_proposals"], "status": "pending",
                      "experiment_path": None} for item in plan["runs"]],
        }
        write_json(status_path, status)

    for item, run_state in zip(plan["runs"], status["runs"]):
        if run_state["status"] == "completed":
            continue
        algorithm, seed = item["algorithm"], item["seed"]
        run_root = root / algorithm / f"seed_{seed}"
        run_root.mkdir(parents=True, exist_ok=True)
        study_path = run_root / f"study_{algorithm}-seed-{seed}"
        config = copy.deepcopy(item["config"])
        config["cache"]["directory"] = str(root / ".evaluation_cache")
        run_state.update(status="running", started_at=run_state.get("started_at", _now()))
        write_json(status_path, status)
        _append_event(root, {"algorithm": algorithm, "seed": seed, "status": "running"})
        experiment_path, experiment_state = _existing_experiment(study_path)
        if experiment_state and experiment_state.get("status") == "completed":
            run_state.update(status="completed", experiment_path=str(experiment_path))
            write_json(status_path, status)
            continue
        try:
            with ResourceMonitor(root):
                if experiment_path is None:
                    experiment_path = run_search(config, run_root)
                else:
                    experiment_path = run_search(config, run_root, resume_path=experiment_path)
        except KeyboardInterrupt:
            run_state.update(status="interrupted",
                             experiment_path=str(experiment_path) if experiment_path else None,
                             finished_at=_now())
            status.update(status="interrupted")
            write_json(status_path, status)
            _append_event(root, {"algorithm": algorithm, "seed": seed,
                                 "status": "interrupted"})
            raise
        except Exception:
            first_error = traceback.format_exc()
            experiment_path, experiment_state = _existing_experiment(study_path)
            if experiment_state and experiment_state.get("status") == "completed":
                run_state.update(status="completed", experiment_path=str(experiment_path),
                                 monitoring_warning=first_error, finished_at=_now())
                write_json(status_path, status)
                _append_event(root, {"algorithm": algorithm, "seed": seed,
                                     "status": "completed_with_warning",
                                     "warning": first_error})
                continue
            try:
                if experiment_path is None:
                    raise RuntimeError("The failed campaign run has no resumable experiment")
                with ResourceMonitor(root):
                    experiment_path = run_search(config, run_root, resume_path=experiment_path)
            except Exception:
                run_state.update(status="failed", experiment_path=str(experiment_path)
                                 if experiment_path else None,
                                 error=first_error, retry_error=traceback.format_exc(),
                                 finished_at=_now())
                write_json(status_path, status)
                _append_event(root, {"algorithm": algorithm, "seed": seed, "status": "failed"})
                LOG.exception("Campaign run failed: %s seed %s", algorithm, seed)
                continue
        run_state.update(status="completed", experiment_path=str(experiment_path),
                         finished_at=_now())
        write_json(status_path, status)
        _append_event(root, {"algorithm": algorithm, "seed": seed, "status": "completed",
                             "experiment_path": str(experiment_path)})

    statuses = [item["status"] for item in status["runs"]]
    status.update(status=("completed" if all(value == "completed" for value in statuses)
                          else "incomplete"), finished_at=_now())
    write_json(status_path, status)
    status["analysis"] = build_campaign_reports(root, status)
    write_json(status_path, status)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="configs/cifar10_extended_nas.yaml")
    parser.add_argument("--output-root", default="experiments/cifar10_extended_nas")
    args = parser.parse_args(argv)
    result = run_extended_campaign(args.config, args.output_root)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
