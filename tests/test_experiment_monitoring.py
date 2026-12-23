import json
import hashlib
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import psutil
import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PROJECT_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import experiment_monitoring as monitoring
import experiment_monitor as monitor_cli
from nas.cache import fingerprint
from nas.optimization.fitness import (
    EVOLUTION_WEIGHTS,
    evolution_fitness_components,
    evolution_fitness_protocol,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_experiment(tmp_path, name, runner_status, *, pid=2_000_000_000,
                     process_start_time="2000-01-01T00:00:00+00:00",
                     experiment_status=None, with_journal=False):
    output = tmp_path / name
    output.mkdir()
    status_path = output / "experiment_status.json"
    status = {
        "experiment_id": name,
        "algorithm": "nsga2",
        "seed": 11,
        "configuration_path": "synthetic.yaml",
        "python_pid": pid,
        "process_start_time": process_start_time,
        "status": runner_status,
        "started_at": "2026-01-01T00:00:00+00:00",
        "last_status_update": "2026-01-01T00:00:00+00:00",
        "output_directory": str(output),
    }
    _write_json(status_path, status)
    if experiment_status is not None or with_journal:
        experiment = output / "study_synthetic" / f"experiment_{name}"
        experiment.mkdir(parents=True)
        if experiment_status is not None:
            _write_json(experiment / "experiment.json", {"status": experiment_status})
        if with_journal:
            _write_json(experiment / "search_checkpoint.json", {
                "completed_iterations": 3,
                "records": [
                    {"architecture_id": "arch-a", "cache_hit": False},
                    {"architecture_id": "arch-a", "cache_hit": True},
                    {"architecture_id": "arch-b", "cache_hit": False},
                ],
            })
            for index, state in enumerate(("completed", "failed", "running"), 1):
                run = experiment / f"run_{index}"
                run.mkdir()
                _write_json(run / "run.json", {"status": state})
    record = monitoring.register_experiment(
        tmp_path / "registry.json", status)
    return output, status_path, record


def _write_evolution_evaluation(experiment, run_id, proposal_index, evaluation_id,
                                genome, objective_metrics, *, cache_hit=False):
    breakdown = evolution_fitness_components(
        objective_metrics,
        {
            "macro_f1": [0, 1],
            "loss": [0, 10],
            "parameters": [0, 10_000_000],
            "flops": [0, 2_000_000_000],
        },
        EVOLUTION_WEIGHTS,
    )
    metrics = {
        **objective_metrics,
        "fitness": breakdown["total"],
        "fitness_components": breakdown["weighted_components"],
        "fitness_normalized_components": breakdown["normalized_components"],
    }
    run_directory = experiment / run_id
    run_directory.mkdir(parents=True)
    metrics_path = run_directory / "metrics.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    checkpoint_path = run_directory / "checkpoint.pt"
    checkpoint_path.write_bytes(f"synthetic-checkpoint-{run_id}".encode("ascii"))
    metrics_hash = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    record = {
        "run_id": run_id,
        "genome": genome,
        "metrics": metrics,
        "architecture_id": f"architecture-{evaluation_id}",
        "evaluation_id": evaluation_id,
        "training_seconds": 1.0,
        "evaluation_seconds": 1.0,
        "epochs_completed": 1,
        "cache_hit": cache_hit,
        "checkpoint_sha256": checkpoint_hash,
    }
    _write_json(run_directory / "run.json", {
        "id": run_id,
        "status": "completed",
        "seed": 11,
        "proposal_index": proposal_index,
        "genome": genome,
        "architecture_id": record["architecture_id"],
        "evaluation_id": evaluation_id,
        "cache_hit": cache_hit,
        "metrics_sha256": metrics_hash,
        "checkpoint_sha256": checkpoint_hash,
    })
    return record


def _make_evolution_experiment(tmp_path, records=(), *, pending=True):
    output = tmp_path / "evolution-output"
    experiment = output / "study_evolution" / "experiment_evolution"
    experiment.mkdir(parents=True)
    protocol = evolution_fitness_protocol(
        {
            "macro_f1": [0, 1], "loss": [0, 10],
            "parameters": [0, 10_000_000], "flops": [0, 2_000_000_000],
        },
        EVOLUTION_WEIGHTS,
    )
    _write_json(experiment / "experiment.json", {
        "id": experiment.name,
        "study_id": experiment.parent.name,
        "algorithm": "evolution",
        "status": "running",
        "fitness_protocol": protocol,
    })
    (experiment / "config.yaml").write_text(yaml.safe_dump({
        "seed": 11,
        "search": {
            "algorithm": "evolution",
            "population": 8,
            "initial_population": 8,
            "iterations": 50,
            "budget": 400,
        },
        "fitness": {
            "weights": EVOLUTION_WEIGHTS,
            "bounds": {
                "macro_f1": [0, 1], "loss": [0, 10],
                "parameters": [0, 10_000_000],
                "flops": [0, 2_000_000_000],
            },
        },
        "training": {"seed": 11, "epochs": 100},
    }), encoding="utf-8")
    journal = {
        "completed_iterations": len(records) // 8,
        "records": list(records),
        "pending": None,
        "generations": [],
    }
    pending_genome = {
        "stem": "unireplknet",
        "stage1": "pplcnetv2",
        "stage2": "convnext",
        "stage3": "shufflenetv2",
        "stage4": "mobilenetv4_uib",
    }
    if pending:
        journal["pending"] = {
            "run_id": "run_active_pending",
            "genome": pending_genome,
        }
        active = experiment / "run_active_pending"
        active.mkdir()
        _write_json(active / "run.json", {
            "id": "run_active_pending",
            "status": "running",
            "seed": 11,
            "proposal_index": len(records),
            "genome": pending_genome,
        })
    journal["checksum"] = fingerprint(journal)
    _write_json(experiment / "search_checkpoint.json", journal)
    (output / "experiment_status.json").write_text(json.dumps({
        "experiment_id": experiment.name,
        "algorithm": "evolution",
        "python_pid": os.getpid(),
        "process_start_time": datetime.fromtimestamp(
            psutil.Process().create_time(), timezone.utc).isoformat(),
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(output),
        "experiment_path": str(experiment),
    }), encoding="utf-8")
    return output, experiment


def test_registry_tracks_multiple_independent_experiments_and_upserts(tmp_path):
    registry_path = tmp_path / "registry.json"
    output = tmp_path / "first"
    output.mkdir()
    status = {
        "experiment_id": "first",
        "algorithm": "evolution",
        "python_pid": 123,
        "process_start_time": "2026-01-01T00:00:00+00:00",
        "started_at": "2026-01-01T00:00:00+00:00",
        "status": "running",
        "configuration_path": "evolution.yaml",
        "output_directory": str(output),
    }

    monitoring.register_experiment(registry_path, status)
    monitoring.register_experiment(registry_path, {**status, "status": "completed"})
    other_output = tmp_path / "second"
    other_output.mkdir()
    monitoring.register_experiment(
        registry_path, {**status, "experiment_id": "second",
                        "output_directory": str(other_output)})

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(registry["experiments"]) == 2
    first = next(item for item in registry["experiments"]
                 if item["experiment_id"] == "first")
    assert first["monitoring_status"] == "registered"
    assert first["configuration"] == "evolution.yaml"
    assert first["pid"] == 123


def test_monitor_reads_journal_and_distinguishes_terminal_and_live_states(tmp_path):
    registry_path = tmp_path / "registry.json"
    monitor_dir = tmp_path / "monitor"
    completed, _, _ = _make_experiment(
        tmp_path, "completed", "completed",
        experiment_status="completed", with_journal=True)
    failed, _, _ = _make_experiment(
        tmp_path, "failed", "failed", experiment_status="failed")
    interrupted, interrupted_status, _ = _make_experiment(
        tmp_path, "interrupted", "running", experiment_status="running")
    live_output = tmp_path / "live"
    live_output.mkdir()
    live_pid = os.getpid()
    live_started = datetime.fromtimestamp(
        psutil.Process(live_pid).create_time(), timezone.utc).isoformat()
    _write_json(live_output / "experiment_status.json", {
        "experiment_id": "live",
        "algorithm": "evolution",
        "python_pid": live_pid,
        "process_start_time": live_started,
        "status": "running",
        "output_directory": str(live_output),
    })
    monitoring.register_experiment(registry_path, {
        "experiment_id": "live", "algorithm": "evolution", "python_pid": live_pid,
        "process_start_time": live_started, "status": "running",
        "output_directory": str(live_output),
    })
    before_interrupted = interrupted_status.read_bytes()

    report = monitoring.monitor_registry(registry_path, monitor_dir)
    by_id = {entry["experiment_id"]: entry for entry in report["experiments"]}

    assert by_id["completed"]["state"] == "completed"
    assert by_id["failed"]["state"] == "failed"
    assert by_id["interrupted"]["state"] == "interrupted"
    assert by_id["live"]["state"] == "running"
    assert by_id["live"]["process_alive"] is True
    assert by_id["completed"]["current_iteration"] == 3
    assert by_id["completed"]["proposal_count"] == 3
    assert by_id["completed"]["unique_architecture_count"] == 2
    assert by_id["completed"]["cache_hit_count"] == 1
    assert by_id["completed"]["completed_run_count"] == 1
    assert by_id["completed"]["failed_run_count"] == 1
    assert by_id["completed"]["running_run_count"] == 1
    assert "evolution" not in by_id["completed"]
    assert interrupted_status.read_bytes() == before_interrupted
    assert (monitor_dir / "monitoring.log").is_file()
    assert completed.is_dir() and failed.is_dir()
    assert {item["event_type"] for item in report["notifications"]} >= {
        "completed", "failed", "process_exited", "recovery_required"}
    recovery = next(item for item in report["notifications"]
                    if item["event_type"] == "recovery_required")
    assert "explicit authorization" in recovery["message"]
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    monitored = {item["experiment_id"]: item["monitoring_status"]
                 for item in registry["experiments"]}
    assert monitored["completed"] == "completed"
    assert monitored["failed"] == "failed"
    assert monitored["interrupted"] == "interrupted"


def test_monitor_does_not_repeat_notifications_for_the_same_event(tmp_path):
    registry_path = tmp_path / "registry.json"
    monitor_dir = tmp_path / "monitor"
    _make_experiment(tmp_path, "stopped", "running")

    first = monitoring.monitor_registry(registry_path, monitor_dir)
    second = monitoring.monitor_registry(registry_path, monitor_dir)

    assert len(first["notifications"]) == 2
    assert second["notifications"] == []
    notification_state = json.loads(
        (monitor_dir / "notification_state.json").read_text(encoding="utf-8"))
    assert len(notification_state["notified_events"]) == 2
    assert len((monitor_dir / "monitoring.log").read_text(
        encoding="utf-8").splitlines()) == 2


def test_evolution_status_best_fitness_components_and_independent_optima(
        tmp_path, capsys):
    genome_a = {
        "stem": "patchify", "stage1": "resnest", "stage2": "convnext",
        "stage3": "mixnet", "stage4": "regnet",
    }
    genome_b = {
        "stem": "light", "stage1": "residual", "stage2": "mbconv",
        "stage3": "regnet", "stage4": "fused_mbconv",
    }
    metrics_a = {
        "macro_f1": .96, "loss": .9, "accuracy": .96,
        "balanced_accuracy": .92, "parameters": 1_500_000,
        "flops": 300_000_000,
    }
    metrics_b = {
        "macro_f1": .80, "loss": .3, "accuracy": .99,
        "balanced_accuracy": .95, "parameters": 100_000,
        "flops": 1_000_000_000,
    }
    tmp_path.mkdir(exist_ok=True)
    output, experiment = _make_evolution_experiment(tmp_path)
    record_b = _write_evolution_evaluation(
        experiment, "run_b", 0, "evaluation-b", genome_b, metrics_b)
    filler_genome = {
        "stem": "resnet", "stage1": "residual", "stage2": "mbconv",
        "stage3": "regnet", "stage4": "fused_mbconv",
    }
    filler_metrics = {
        "macro_f1": .7, "loss": 5.0, "accuracy": .75,
        "balanced_accuracy": .70, "parameters": 5_000_000,
        "flops": 1_500_000_000,
    }
    filler_records = [
        _write_evolution_evaluation(
            experiment, f"run_filler_{index}", index,
            f"evaluation-filler-{index}", filler_genome, filler_metrics)
        for index in range(1, 8)
    ]
    journal_path = experiment / "search_checkpoint.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    initial_records = [record_b, *filler_records]
    journal["records"] = initial_records
    journal["completed_iterations"] = 1
    journal["generations"] = [{"generation": 1}]
    pending_path = experiment / "run_active_pending" / "run.json"
    pending_run = json.loads(pending_path.read_text(encoding="utf-8"))
    pending_run["proposal_index"] = 8
    _write_json(pending_path, pending_run)
    journal["checksum"] = fingerprint(
        {key: value for key, value in journal.items() if key != "checksum"})
    _write_json(journal_path, journal)
    before_better_result = monitoring.inspect_experiment(output)["evolution"]
    assert before_better_result["best_fitness_run_id"] == "run_b"

    record_a = _write_evolution_evaluation(
        experiment, "run_a", 8, "evaluation-a", genome_a, metrics_a)
    record_a_cache = _write_evolution_evaluation(
        experiment, "run_a_cache", 9, "evaluation-a", genome_a, metrics_a,
        cache_hit=True)
    journal["records"] = [*initial_records, record_a, record_a_cache]
    pending_run["proposal_index"] = 10
    _write_json(pending_path, pending_run)
    journal["checksum"] = fingerprint(
        {key: value for key, value in journal.items() if key != "checksum"})
    _write_json(journal_path, journal)

    snapshot = monitoring.inspect_experiment(output)
    evolution = snapshot["evolution"]
    serialized = json.dumps(snapshot, allow_nan=False, separators=(",", ":"))
    monitor_cli.main([
        "--status",
        "--registry", str(tmp_path / "missing-registry.json"),
        "--output-dir", str(output),
    ])
    compact_json = capsys.readouterr().out.strip()
    parsed_json = json.loads(compact_json)
    json_evolution = parsed_json["experiments"][0]["evolution"]

    expected_a = evolution_fitness_components(
        metrics_a,
        {
            "macro_f1": [0, 1], "loss": [0, 10],
            "parameters": [0, 10_000_000], "flops": [0, 2_000_000_000],
        },
        EVOLUTION_WEIGHTS,
    )
    expected_b = evolution_fitness_components(
        metrics_b,
        {
            "macro_f1": [0, 1], "loss": [0, 10],
            "parameters": [0, 10_000_000], "flops": [0, 2_000_000_000],
        },
        EVOLUTION_WEIGHTS,
    )
    assert snapshot["algorithm"] == "evolution"
    assert "evolution" in json.loads(serialized)
    assert len(compact_json.splitlines()) == 1
    assert isinstance(json_evolution["best_fitness"], (int, float))
    assert isinstance(json_evolution["best_fitness_run_id"], str)
    assert isinstance(json_evolution["best_fitness_genome"], dict)
    assert json_evolution["best_fitness"] == pytest.approx(
        evolution["best_fitness"])
    assert "N/A" not in compact_json
    assert evolution["best_fitness"] == pytest.approx(expected_a["total"])
    assert evolution["best_fitness_run_id"] == "run_a"
    assert evolution["best_fitness_iteration"] == 2
    assert evolution["best_fitness_validation_loss"] == .9
    assert evolution["best_fitness_macro_f1"] == .96
    assert evolution["best_fitness_accuracy"] == .96
    assert evolution["best_fitness_balanced_accuracy"] == .92
    assert evolution["best_fitness_parameters"] == 1_500_000
    assert evolution["best_fitness_flops"] == 300_000_000
    assert evolution["best_fitness_genome"] == genome_a
    assert evolution["best_fitness_components"]["macro_f1_contribution"] == \
        pytest.approx(expected_a["weighted_components"]["macro_f1"])
    assert evolution["best_fitness_components"]["validation_loss_contribution"] == \
        pytest.approx(expected_a["weighted_components"]["loss"])
    assert evolution["best_fitness_components"]["parameter_contribution"] == \
        pytest.approx(expected_a["weighted_components"]["parameters"])
    assert evolution["best_fitness_components"]["flops_contribution"] == \
        pytest.approx(expected_a["weighted_components"]["flops"])
    assert evolution["best_fitness_components"]["weights"] == EVOLUTION_WEIGHTS
    assert evolution["best_fitness_components"]["references"] == {
        "loss_denominator": math.log(10),
        "parameters": 10_000_000.0,
        "flops": 2_000_000_000.0,
    }

    assert evolution["best_validation_loss"] == .3
    assert evolution["best_validation_loss_run_id"] == "run_b"
    assert evolution["best_validation_loss_iteration"] == 1
    assert evolution["best_validation_loss_macro_f1"] == .80
    assert evolution["best_macro_f1"] == .96
    assert evolution["best_macro_f1_run_id"] == "run_a"
    assert evolution["best_macro_f1_iteration"] == 2
    assert evolution["best_macro_f1_validation_loss"] == .9
    assert evolution["best_accuracy"] == .99
    assert evolution["best_accuracy_run_id"] == "run_b"
    assert evolution["best_accuracy_iteration"] == 1
    assert evolution["best_balanced_accuracy"] == .95
    assert evolution["best_balanced_accuracy_run_id"] == "run_b"
    assert evolution["best_balanced_accuracy_iteration"] == 1
    assert evolution["fewest_parameters"] == 100_000
    assert evolution["fewest_parameters_run_id"] == "run_b"
    assert evolution["fewest_parameters_iteration"] == 1
    assert evolution["lowest_flops"] == 300_000_000
    assert evolution["lowest_flops_run_id"] == "run_a"
    assert evolution["lowest_flops_iteration"] == 2
    assert evolution["verified_run_record_count"] == 10
    assert evolution["unique_evaluation_count"] == 9
    assert evolution["duplicate_cache_records_skipped"] == 1
    assert evolution["best_fitness_run_id"] != evolution[
        "best_validation_loss_run_id"]
    assert evolution["best_fitness_genome"] != genome_b
    assert snapshot["active_training"]["active_run_id"] == "run_active_pending"
    assert evolution["sources"]["journal"] == str(journal_path)


def test_evolution_status_is_null_before_any_completed_run(tmp_path):
    output, _experiment = _make_evolution_experiment(
        tmp_path, records=(), pending=False)

    snapshot = monitoring.inspect_experiment(output)
    evolution = snapshot["evolution"]

    for field in (
        "best_fitness", "best_fitness_run_id", "best_fitness_iteration",
        "best_fitness_validation_loss", "best_fitness_macro_f1",
        "best_fitness_accuracy", "best_fitness_balanced_accuracy",
        "best_fitness_parameters", "best_fitness_flops",
        "best_fitness_genome", "best_validation_loss",
        "best_validation_loss_run_id", "best_macro_f1",
        "best_macro_f1_run_id", "best_accuracy", "best_accuracy_run_id",
        "best_balanced_accuracy", "fewest_parameters", "lowest_flops",
    ):
        assert evolution[field] is None
    assert evolution["verified_run_record_count"] == 0
    assert evolution["unique_evaluation_count"] == 0
    assert evolution["best_fitness_components"]["macro_f1_contribution"] is None
    assert evolution["best_fitness_components"]["weights"] == EVOLUTION_WEIGHTS
    assert evolution["best_fitness_components"]["normalization"]["loss"] == \
        "loss / ln(10)"


def test_evolution_status_skips_completed_record_with_metrics_checksum_mismatch(
        tmp_path):
    genome = {
        "stem": "light", "stage1": "residual", "stage2": "mbconv",
        "stage3": "regnet", "stage4": "fused_mbconv",
    }
    metrics = {
        "macro_f1": .8, "loss": .3, "accuracy": .81,
        "balanced_accuracy": .8, "parameters": 100_000,
        "flops": 100_000_000,
    }
    output, experiment = _make_evolution_experiment(tmp_path)
    record = _write_evolution_evaluation(
        experiment, "run_corrupt_metrics", 0, "evaluation-corrupt",
        genome, metrics)
    (experiment / record["run_id"] / "metrics.json").write_text(
        "{\"fitness\":999}", encoding="utf-8")
    journal_path = experiment / "search_checkpoint.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    journal["records"] = [record]
    journal["checksum"] = fingerprint(
        {key: value for key, value in journal.items() if key != "checksum"})
    _write_json(journal_path, journal)

    evolution = monitoring.inspect_experiment(output)["evolution"]

    assert evolution["best_fitness"] is None
    assert evolution["verified_run_record_count"] == 0
    assert any("metrics.json checksum" in issue
               for issue in evolution["issues"])


def test_active_training_status_uses_only_readable_run_journal_and_log_files(
        tmp_path):
    output = tmp_path / "legacy"
    experiment = output / "study_synthetic" / "experiment_active"
    run = experiment / "run_active"
    run.mkdir(parents=True)
    started = datetime.now().astimezone().replace(tzinfo=None)
    started_utc = started.astimezone(timezone.utc).isoformat()
    genome = {
        "stem": "light",
        "stage1": "residual",
        "stage2": "residual",
        "stage3": "residual",
        "stage4": "residual",
    }
    _write_json(experiment / "experiment.json", {
        "id": "experiment_active",
        "study_id": "study_synthetic",
        "algorithm": "nsga2",
        "status": "running",
    })
    (experiment / "config.yaml").write_text(yaml.safe_dump({
        "training": {
            "epochs": 100,
            "checkpoint_monitor": "validation_loss",
            "early_stopping": {
                "enabled": True,
                "monitor": "validation_loss",
                "mode": "min",
                "patience": 8,
                "min_delta": .001,
            },
            "scheduler": {
                "name": "plateau",
                "monitor": "validation_loss",
                "patience": 4,
                "factor": .5,
            },
        },
    }), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({
        "id": "run_active",
        "status": "running",
        "seed": 11,
        "proposal_index": 2,
        "started_at": started_utc,
        "genome": genome,
    }), encoding="utf-8")
    (run / "checkpoint.pt").write_bytes(b"status must never load checkpoints")
    records = [
        {
            "run_id": "run_loss",
            "genome": {**genome, "stem": "resnet"},
            "metrics": {
                "macro_f1": .80, "loss": .40,
                "parameters": 100, "flops": 1000,
            },
        },
        {
            "run_id": "run_f1",
            "genome": {**genome, "stem": "patchify"},
            "metrics": {
                "macro_f1": .90, "loss": .60,
                "parameters": 80, "flops": 1500,
            },
        },
    ]
    _write_json(experiment / "search_checkpoint.json", {
        "completed_iterations": 2,
        "records": records,
        "pending": {"run_id": "run_active", "genome": genome},
        "early_stopping_config": {
            "enabled": True, "metric": "hypervolume", "patience": 5,
            "min_iterations": 10, "max_iterations": 50,
        },
        "early_stopping_state": {
            "early_stopping_enabled": True, "metric": "hypervolume",
            "patience_counter": 1, "patience": 5, "min_iterations": 10,
            "configured_max_iterations": 50,
            "best_hypervolume": .75, "global_best_macro_f1": .90,
            "early_stopping_stop_reason": None,
        },
        "generations": [{"archive": [{}, {}]}],
    })
    log_path = output / "logs" / "runner.log"
    log_path.parent.mkdir(parents=True)
    old_log_time = (started - timedelta(seconds=5)).strftime(
        "%Y-%m-%d %H:%M:%S,%f")[:-3]
    latest_log_time = (started + timedelta(seconds=5)).strftime(
        "%Y-%m-%d %H:%M:%S,%f")[:-3]
    log_path.write_text(
        f"{old_log_time} INFO nas.training: Validation epoch 99: val_loss=0.01 "
        "early_stopping_monitor=loss early_stopping_best=0.01 counter=0/8 "
        "checkpoint_epoch=99 best_validation_loss=0.01 learning_rate=0.001\n"
        f"{latest_log_time} INFO nas.training: Validation epoch 3: val_loss=0.44 "
        "early_stopping_monitor=loss early_stopping_best=0.44 counter=3/8 "
        "checkpoint_epoch=3 best_validation_loss=0.44 learning_rate=0.0005\n"
        f"{latest_log_time} INFO nas.training: Scheduler changed learning rate at epoch 3: 0.001 -> 0.0005\n",
        encoding="utf-8")

    process_start = datetime.fromtimestamp(
        psutil.Process().create_time(), timezone.utc).isoformat()
    _write_json(output / "experiment_status.json", {
        "experiment_id": "legacy",
        "algorithm": "nsga2",
        "python_pid": os.getpid(),
        "process_start_time": process_start,
        "status": "running",
        "started_at": started_utc,
        "output_directory": str(output),
        "experiment_path": str(experiment),
        "log_files": {"runner": str(log_path)},
    })
    files_before = {
        path: path.read_bytes()
        for path in output.rglob("*") if path.is_file()
    }

    snapshot = monitoring.inspect_experiment(output)
    training = snapshot["active_training"]
    serialized = json.dumps(snapshot, separators=(",", ":"), allow_nan=False)

    assert "N/A" not in serialized
    assert json.loads(serialized)["active_training"]["latest_epoch"] == \
        training["latest_epoch"]
    assert snapshot["state"] == "running"
    assert snapshot["current_iteration"] == 2
    assert snapshot["proposal_count"] == 2
    assert snapshot["running_run_count"] == 1
    assert training["active_run_id"] == "run_active"
    assert training["genome"] == genome
    assert training["completed_epochs"] is None
    assert training["maximum_epochs"] == 100
    assert training["last_completed_epoch"] is None
    assert training["last_logged_epoch"] == 3
    assert training["latest_epoch"]["validation_loss"] == .44
    assert training["latest_epoch"]["train_loss"] is None
    assert training["latest_epoch"]["validation_accuracy"] is None
    assert training["best_validation"]["loss"] == .44
    assert training["best_validation"]["epoch"] == 3
    assert training["best_validation"]["macro_f1"] is None
    assert training["cnn_early_stopping"]["counter"] == 3
    assert training["cnn_early_stopping"]["patience"] == 8
    assert training["cnn_early_stopping"]["monitor"] == "validation_loss"
    assert training["learning_rate"]["current"] == .0005
    assert training["learning_rate"]["scheduler_patience"] == 4
    assert training["learning_rate"]["scheduler_bad_epochs"] is None
    assert training["learning_rate"]["reduction_occurred"] is True
    assert training["nas_early_stopping"]["patience_counter"] == 1
    assert training["nas_early_stopping"]["patience"] == 5
    assert training["nas_early_stopping"]["best_hypervolume"] == .75
    assert training["pareto"]["archive_size"] == 2
    assert training["pareto"]["best_macro_f1"]["run_id"] == "run_f1"
    assert training["pareto"]["lowest_validation_loss"]["run_id"] == "run_loss"
    assert training["pareto"]["fewest_parameters"]["run_id"] == "run_f1"
    assert training["pareto"]["lowest_flops"]["run_id"] == "run_loss"
    assert training["sources"]["run_record"] == str(run / "run.json")
    assert training["sources"].get("checkpoint") is None
    assert training["sources"]["runner_log"] == str(log_path)
    assert training["notes"]
    assert {path: path.read_bytes() for path in files_before} == files_before
    assert not list(output.rglob("*.tmp"))
    log_path.unlink()
    without_history = monitoring.inspect_experiment(output)["active_training"]
    assert without_history["last_logged_epoch"] is None
    assert any("epoch metrics have not been recorded" in note
               for note in without_history["notes"])


def test_monitor_skips_when_another_instance_holds_the_lock(tmp_path):
    if platform.system() != "Windows" and os.name != "posix":
        pytest.skip("File locking is only implemented for Windows and POSIX")
    monitor_dir = tmp_path / "monitor"
    lock_path = monitor_dir / "monitor.lock"
    ready = subprocess.Popen(
        [
            sys.executable, "-c",
            "import sys,time; "
            f"sys.path.insert(0, {str(SCRIPTS)!r}); "
            "from experiment_monitoring import file_lock; "
            f"lock=file_lock({str(lock_path)!r}); "
            "lock.__enter__(); print('locked', flush=True); time.sleep(2); "
            "lock.__exit__(None,None,None)",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert ready.stdout.readline().strip() == "locked"
        report = monitoring.monitor_registry(
            tmp_path / "missing-registry.json", monitor_dir)
        assert report["skipped"] is True
        assert "already running" in report["reason"]
    finally:
        ready.wait(timeout=10)


def test_monitor_cli_and_manual_powershell_wrapper_use_only_local_paths(tmp_path):
    output, _, _ = _make_experiment(tmp_path, "stopped", "running")
    registry_path = tmp_path / "registry.json"
    monitor_dir = tmp_path / "monitor"
    command = [
        sys.executable, str(SCRIPTS / "experiment_monitor.py"),
        "--registry", str(registry_path),
        "--monitor-directory", str(monitor_dir),
    ]
    checked = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert checked.returncode == 0, checked.stderr
    report = json.loads(checked.stdout)
    assert report["experiments"][0]["output_directory"] == str(output)

    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if platform.system() != "Windows" or not powershell:
        pytest.skip("Windows PowerShell is required for wrapper integration")
    wrapped = subprocess.run(
        [
            powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(SCRIPTS / "monitor_experiments.ps1"),
            "-RegistryPath", str(registry_path),
            "-MonitorDirectory", str(monitor_dir),
            "-PythonExe", sys.executable,
            "-NoNotifications",
        ],
        capture_output=True, text=True, timeout=30)
    assert wrapped.returncode == 0, wrapped.stderr
    wrapped_report = json.loads(wrapped.stdout.strip().splitlines()[-1])
    assert wrapped_report["experiments"][0]["state"] == "interrupted"


def test_scheduled_task_scripts_parse_without_registering_a_task():
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if platform.system() != "Windows" or not powershell:
        pytest.skip("Windows PowerShell is required for Task Scheduler scripts")
    paths = [
        PROJECT_ROOT / "LEGONAS_Manager.ps1",
        SCRIPTS / "start_campaign.ps1",
        SCRIPTS / "monitor_experiments.ps1",
        SCRIPTS / "register_experiment_monitor.ps1",
        SCRIPTS / "unregister_experiment_monitor.ps1",
        SCRIPTS / "get_experiment_monitor_task.ps1",
    ]
    quoted_paths = ",".join(
        "'" + str(path).replace("'", "''") + "'" for path in paths)
    command = (
        f"$paths=@({quoted_paths}); foreach($path in $paths) {{ "
        "$tokens=$null; $errors=$null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$path,[ref]$tokens,[ref]$errors) | Out-Null; "
        "if($errors.Count -gt 0) { $errors | Out-String | Write-Error; exit 1 } "
        "}; exit 0"
    )
    checked = subprocess.run(
        [powershell, "-NoProfile", "-Command", command],
        capture_output=True, text=True, timeout=30)
    assert checked.returncode == 0, checked.stderr
    registration = (SCRIPTS / "register_experiment_monitor.ps1").read_text(
        encoding="utf-8")
    assert "foreach ($hour in 0..23)" in registration
    assert "-MultipleInstances IgnoreNew" in registration
    assert "Register-ScheduledTask" in registration
