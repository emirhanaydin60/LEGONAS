"""Local registry and monitoring helpers for independent LEGONAS experiments."""

from contextlib import contextmanager
from collections import deque
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import psutil
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MONITOR_DIRECTORY = PROJECT_ROOT / "experiments" / "monitoring"
DEFAULT_REGISTRY_PATH = DEFAULT_MONITOR_DIRECTORY / "registry.json"


class MonitorAlreadyRunning(RuntimeError):
    """Raised when another local monitor instance holds the monitor lock."""


@contextmanager
def file_lock(path, *, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+b")
    acquired = False
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            msvcrt.locking(stream.fileno(), mode, 1)
        else:
            import fcntl

            operation = fcntl.LOCK_EX
            if not blocking:
                operation |= fcntl.LOCK_NB
            fcntl.flock(stream.fileno(), operation)
        acquired = True
    except OSError as exc:
        if not blocking:
            stream.close()
            raise MonitorAlreadyRunning(f"Lock is already held: {path}") from exc
        stream.close()
        raise
    try:
        yield
    finally:
        if acquired:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            finally:
                stream.close()


def _read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _registry_identity(output_directory):
    return os.path.normcase(os.path.normpath(str(Path(output_directory).resolve())))


def _read_registry(registry_path):
    registry = _read_json(registry_path, {"version": 1, "experiments": []})
    if not isinstance(registry, dict) or registry.get("version") != 1:
        raise ValueError(f"Unsupported experiment registry: {registry_path}")
    if not isinstance(registry.get("experiments"), list):
        raise ValueError(f"Invalid experiment registry entries: {registry_path}")
    return registry


def register_experiment(registry_path, status):
    """Add or refresh one experiment record without duplicating its journal."""
    output_directory = Path(status["output_directory"]).resolve()
    registry_id = _registry_identity(output_directory)
    record = {
        "registry_id": registry_id,
        "experiment_id": status.get("experiment_id", output_directory.name),
        "algorithm": status.get("algorithm"),
        "output_directory": str(output_directory),
        "status_file": str(output_directory / "experiment_status.json"),
        "pid": status.get("python_pid"),
        "process_start_time": status.get("process_start_time"),
        "started_at": status.get("started_at") or status.get("created_at"),
        "configuration": status.get("configuration_path"),
        "monitoring_status": "registered",
        "last_monitored_at": None,
    }
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(registry_path.with_suffix(registry_path.suffix + ".lock")):
        registry = _read_registry(registry_path)
        entries = {
            entry.get("registry_id"): entry
            for entry in registry["experiments"]
            if isinstance(entry, dict) and entry.get("registry_id")
        }
        previous = entries.get(registry_id, {})
        if (previous.get("process_start_time")
                == record["process_start_time"]):
            record["monitoring_status"] = previous.get(
                "monitoring_status", "registered")
            record["last_monitored_at"] = previous.get("last_monitored_at")
        previous.update(record)
        entries[registry_id] = previous
        registry["experiments"] = list(entries.values())
        _atomic_write_json(registry_path, registry)
    return record


def _update_monitoring_status(registry_path, record, status, checked_at):
    registry_path = Path(registry_path)
    with file_lock(registry_path.with_suffix(registry_path.suffix + ".lock")):
        registry = _read_registry(registry_path)
        updated = False
        for entry in registry["experiments"]:
            if entry.get("registry_id") == record["registry_id"]:
                entry["monitoring_status"] = status
                entry["last_monitored_at"] = checked_at
                updated = True
                break
        if updated:
            _atomic_write_json(registry_path, registry)


def _append_monitor_log(log_path, entry):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = log_path.with_suffix(log_path.suffix + ".lock")
    with file_lock(lock_path):
        with log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def _same_process(pid, expected_start_time):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        process = psutil.Process(pid)
        if expected_start_time:
            expected = datetime.fromisoformat(expected_start_time).timestamp()
            return abs(process.create_time() - expected) < 2.0
        return process.is_running()
    except (psutil.Error, ValueError, TypeError):
        return False


def _finite_number(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _integer(value):
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _history_row_from_json(item):
    train = item.get("train") if isinstance(item.get("train"), dict) else {}
    validation = (
        item.get("validation")
        if isinstance(item.get("validation"), dict) else {})
    return {
        "epoch": _integer(item.get("epoch")),
        "train_loss": _finite_number(train.get("loss")),
        "train_accuracy": _finite_number(train.get("accuracy")),
        "validation_loss": _finite_number(validation.get("loss")),
        "validation_accuracy": _finite_number(validation.get("accuracy")),
        "validation_macro_f1": _finite_number(validation.get("macro_f1")),
        "validation_balanced_accuracy": _finite_number(
            validation.get("balanced_accuracy")),
        "early_stopping_counter": _integer(item.get("early_stopping_counter")),
        "early_stopping_best": _finite_number(item.get("early_stopping_best")),
        "early_stopping_patience": _integer(item.get("early_stopping_patience")),
        "learning_rate": _finite_number(item.get("learning_rate")),
        "next_learning_rate": _finite_number(item.get("next_learning_rate")),
        "learning_rate_changed": item.get("learning_rate_changed"),
        "source": "history.json",
    }


def _read_epoch_history(run_directory, issues, sources):
    run_directory = Path(run_directory)
    history_json = run_directory / "history.json"
    if history_json.is_file():
        sources["epoch_history"] = str(history_json)
        try:
            values = _read_json(history_json)
            if not isinstance(values, list):
                raise ValueError("history.json must contain a list")
            return [_history_row_from_json(value) for value in values
                    if isinstance(value, dict)]
        except (OSError, ValueError, TypeError) as exc:
            issues.append(
                f"Unable to read active history.json: {type(exc).__name__}: {exc}")

    history_csv = run_directory / "history.csv"
    if history_csv.is_file():
        sources["epoch_history"] = str(history_csv)
        rows = []
        try:
            with history_csv.open(encoding="utf-8", newline="") as stream:
                for item in csv.DictReader(stream):
                    epoch = item.get("epoch")
                    rows.append({
                        "epoch": _integer(epoch),
                        "train_loss": _finite_number(item.get("train_loss")),
                        "train_accuracy": _finite_number(item.get("train_accuracy")),
                        "validation_loss": _finite_number(item.get("validation_loss")),
                        "validation_accuracy": _finite_number(
                            item.get("validation_accuracy")),
                        "validation_macro_f1": _finite_number(
                            item.get("validation_macro_f1")),
                        "validation_balanced_accuracy": _finite_number(
                            item.get("validation_balanced_accuracy")),
                        "early_stopping_counter": _integer(
                            item.get("early_stopping_counter")),
                        "early_stopping_best": _finite_number(
                            item.get("early_stopping_best")),
                        "early_stopping_patience": _integer(
                            item.get("early_stopping_patience")),
                        "learning_rate": _finite_number(item.get("learning_rate")),
                        "next_learning_rate": _finite_number(
                            item.get("next_learning_rate")),
                        "learning_rate_changed": (
                            item.get("learning_rate_changed", "").casefold()
                            == "true"),
                        "source": "history.csv",
                    })
            return rows
        except (OSError, csv.Error, ValueError, TypeError) as exc:
            issues.append(
                f"Unable to read active history.csv: {type(exc).__name__}: {exc}")
    return []


_VALIDATION_LOG = re.compile(
    r"Validation epoch (?P<epoch>\d+): val_loss=(?P<loss>[^ ]+)"
    r".*?early_stopping_best=(?P<early_best>[^ ]+)"
    r" counter=(?P<counter>\d+)/(?P<patience>[^ ]+)"
    r" checkpoint_epoch=(?P<checkpoint_epoch>[^ ]+)"
    r" best_validation_loss=(?P<best_loss>[^ ]+)"
    r" learning_rate=(?P<learning_rate>[^ ]+)"
)
_LOG_TIMESTAMP = re.compile(r"^(?P<timestamp>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)")
_SCHEDULER_CHANGE = re.compile(
    r"Scheduler changed learning rate at epoch (?P<epoch>\d+): "
    r"(?P<old>[^ ]+) -> (?P<new>[^ ]+)")


def _read_active_training_log(log_path, run_record, issues, sources):
    log_path = Path(log_path) if log_path else None
    if log_path is None or not log_path.is_file():
        return [], []
    sources["runner_log"] = str(log_path)
    try:
        started = run_record.get("started_at") or run_record.get("created_at")
        started_local = (
            datetime.fromisoformat(started).astimezone().replace(tzinfo=None)
            if started else None)
    except (TypeError, ValueError):
        started_local = None
        issues.append("Cannot attribute runner.log entries: active run start time is invalid")
    if started_local is not None:
        sources["runner_log_scope"] = (
            f"timestamps at or after active run started_at ({started})")

    validations = []
    scheduler_changes = []
    try:
        with log_path.open(encoding="utf-8") as stream:
            for line in stream:
                timestamp_match = _LOG_TIMESTAMP.match(line)
                if timestamp_match is None:
                    continue
                try:
                    timestamp = datetime.strptime(
                        timestamp_match.group("timestamp"), "%Y-%m-%d %H:%M:%S,%f")
                except ValueError:
                    continue
                if started_local is None or timestamp < started_local:
                    continue
                validation_match = _VALIDATION_LOG.search(line)
                if validation_match:
                    fields = validation_match.groupdict()
                    validations.append({
                        "epoch": int(fields["epoch"]),
                        "validation_loss": _finite_number(fields["loss"]),
                        "early_stopping_best": _finite_number(fields["early_best"]),
                        "early_stopping_counter": int(fields["counter"]),
                        "early_stopping_patience": (
                            int(fields["patience"])
                            if fields["patience"].isdigit() else None),
                        "checkpoint_epoch": (
                            int(fields["checkpoint_epoch"])
                            if fields["checkpoint_epoch"].isdigit() else None),
                        "best_validation_loss": _finite_number(fields["best_loss"]),
                        "next_learning_rate": _finite_number(fields["learning_rate"]),
                        "timestamp": timestamp.isoformat(),
                        "source": str(log_path),
                    })
                scheduler_match = _SCHEDULER_CHANGE.search(line)
                if scheduler_match:
                    scheduler_changes.append({
                        "epoch": int(scheduler_match.group("epoch")),
                        "old_learning_rate": _finite_number(
                            scheduler_match.group("old")),
                        "new_learning_rate": _finite_number(
                            scheduler_match.group("new")),
                        "timestamp": timestamp.isoformat(),
                    })
    except (OSError, UnicodeError) as exc:
        issues.append(
            f"Unable to read active runner.log: {type(exc).__name__}: {exc}")
    return validations, scheduler_changes


def _metric_record(metric, record):
    metrics = record.get("metrics") if isinstance(record, dict) else None
    if not isinstance(metrics, dict):
        return None
    value = _finite_number(metrics.get(metric))
    if value is None:
        return None
    return {
        "value": value,
        "run_id": record.get("run_id"),
        "genome": record.get("genome"),
    }


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _journal_checksum_valid(journal):
    checksum = journal.get("checksum")
    if not isinstance(checksum, str):
        return False
    payload = {key: value for key, value in journal.items() if key != "checksum"}
    try:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return False
    return hashlib.sha256(encoded).hexdigest() == checksum


def _proposal_iteration(proposal_index, search_config):
    proposal_index = _integer(proposal_index)
    initial_population = _integer(search_config.get("initial_population"))
    population = _integer(search_config.get("population"))
    if (proposal_index is None or proposal_index < 0
            or initial_population is None or initial_population < 1
            or population is None or population < 1):
        return None
    if proposal_index < initial_population:
        return 1
    return 2 + (proposal_index - initial_population) // population


def _verify_evolution_record(experiment_directory, record):
    run_id = record.get("run_id")
    if (not isinstance(run_id, str) or not run_id.startswith("run_")
            or Path(run_id).name != run_id):
        raise ValueError("invalid run_id")
    run_directory = Path(experiment_directory) / run_id
    run_path = run_directory / "run.json"
    metrics_path = run_directory / "metrics.json"
    checkpoint_path = run_directory / "checkpoint.pt"
    if not run_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError("run.json or metrics.json is missing")
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size <= 0:
        raise FileNotFoundError("completed run checkpoint reference is missing")
    run = _read_json(run_path)
    metrics = _read_json(metrics_path)
    if not isinstance(run, dict) or not isinstance(metrics, dict):
        raise ValueError("run record or metrics is not a JSON object")
    if run.get("status") != "completed":
        raise ValueError("run.json is not completed")
    if run.get("id") != run_id or run.get("genome") != record.get("genome"):
        raise ValueError("run identity or genome does not match the journal")
    if run.get("evaluation_id") != record.get("evaluation_id"):
        raise ValueError("evaluation identity does not match the journal")
    if run.get("architecture_id") != record.get("architecture_id"):
        raise ValueError("architecture identity does not match the journal")
    if run.get("cache_hit") != record.get("cache_hit"):
        raise ValueError("cache-hit flag does not match the journal")
    metrics_sha256 = run.get("metrics_sha256")
    if (not isinstance(metrics_sha256, str)
            or _sha256_file(metrics_path) != metrics_sha256):
        raise ValueError("metrics.json checksum does not match run.json")
    if metrics != record.get("metrics"):
        raise ValueError("metrics.json content does not match the search journal")
    checkpoint_sha256 = run.get("checkpoint_sha256")
    if (not isinstance(checkpoint_sha256, str)
            or checkpoint_sha256 != record.get("checkpoint_sha256")):
        raise ValueError("checkpoint references do not match run.json and journal")
    if isinstance(run.get("proposal_index"), bool) \
            or not isinstance(run.get("proposal_index"), int):
        raise ValueError("run.json proposal_index is missing or invalid")
    return {
        "run_id": run_id,
        "run_path": run_path,
        "metrics_path": metrics_path,
        "proposal_index": run["proposal_index"],
        "cache_hit": bool(record.get("cache_hit")),
        "evaluation_id": record.get("evaluation_id"),
        "genome": record.get("genome"),
        "metrics": metrics,
    }


def _evolution_detail(experiment_directory, journal, experiment_state):
    experiment_directory = (
        Path(experiment_directory) if experiment_directory is not None else None)
    detail = {
        "best_fitness": None,
        "best_fitness_run_id": None,
        "best_fitness_iteration": None,
        "best_fitness_validation_loss": None,
        "best_fitness_macro_f1": None,
        "best_fitness_accuracy": None,
        "best_fitness_balanced_accuracy": None,
        "best_fitness_parameters": None,
        "best_fitness_flops": None,
        "best_fitness_genome": None,
        "best_fitness_components": {
            "macro_f1_contribution": None,
            "validation_loss_contribution": None,
            "parameter_contribution": None,
            "flops_contribution": None,
            "normalized_values": {
                "macro_f1": None, "loss": None,
                "parameters": None, "flops": None,
            },
            "weights": None,
            "normalization": None,
            "references": None,
        },
        "best_validation_loss": None,
        "best_validation_loss_run_id": None,
        "best_validation_loss_iteration": None,
        "best_validation_loss_macro_f1": None,
        "best_macro_f1": None,
        "best_macro_f1_run_id": None,
        "best_macro_f1_iteration": None,
        "best_macro_f1_validation_loss": None,
        "best_accuracy": None,
        "best_accuracy_run_id": None,
        "best_accuracy_iteration": None,
        "best_balanced_accuracy": None,
        "best_balanced_accuracy_run_id": None,
        "best_balanced_accuracy_iteration": None,
        "fewest_parameters": None,
        "fewest_parameters_run_id": None,
        "fewest_parameters_iteration": None,
        "lowest_flops": None,
        "lowest_flops_run_id": None,
        "lowest_flops_iteration": None,
        "verified_run_record_count": 0,
        "unique_evaluation_count": 0,
        "duplicate_cache_records_skipped": 0,
        "sources": {
            "journal": (
                str(experiment_directory / "search_checkpoint.json")
                if experiment_directory else None),
            "experiment_metadata": (
                str(experiment_directory / "experiment.json")
                if experiment_directory else None),
            "experiment_config": (
                str(experiment_directory / "config.yaml")
                if experiment_directory else None),
        },
        "issues": [],
    }
    if experiment_directory is None or not isinstance(journal, dict):
        detail["issues"].append(
            "Evolution experiment directory or search journal is unavailable")
        return detail
    if not _journal_checksum_valid(journal):
        detail["issues"].append(
            "Search journal checksum is invalid; no Evolution fitness records were used")
        return detail

    experiment_metadata = (
        experiment_state if isinstance(experiment_state, dict) else {})
    fitness_protocol = experiment_metadata.get("fitness_protocol") or {}
    config_path = Path(experiment_directory) / "config.yaml"
    try:
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict):
            raise ValueError("experiment config must be a mapping")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        config = {}
        detail["issues"].append(
            f"Unable to read Evolution fitness config: {type(exc).__name__}: {exc}")

    fitness_config = config.get("fitness") or {}
    weights = fitness_protocol.get("weights") or fitness_config.get("weights")
    references = fitness_protocol.get("references")
    if references is None:
        bounds = fitness_config.get("bounds") or {}
        references = {
            "loss_denominator": None,
            "parameters": (
                _finite_number((bounds.get("parameters") or [None, None])[1])),
            "flops": _finite_number((bounds.get("flops") or [None, None])[1]),
        }
    normalization = fitness_protocol.get("normalization")
    if normalization is None:
        normalization = {
            "macro_f1": "1 - macro_f1",
            "loss": "loss / ln(10)",
            "parameters": "parameters / parameter_reference",
            "flops": "flops / flops_reference",
        }
    detail["best_fitness_components"].update(
        weights=weights,
        normalization=normalization,
        references=references,
        formula=fitness_protocol.get("formula"),
    )

    search_config = config.get("search") or {}
    verified = []
    seen_evaluations = {}
    conflicted_evaluations = set()
    duplicate_count = 0
    for record in journal.get("records", []):
        if not isinstance(record, dict):
            detail["issues"].append("Non-object proposal record skipped")
            continue
        evaluation_id = record.get("evaluation_id")
        if not isinstance(evaluation_id, str) or not evaluation_id:
            detail["issues"].append(
                f"Run {record.get('run_id')} skipped: evaluation_id is missing")
            continue
        try:
            verified_record = _verify_evolution_record(
                experiment_directory, record)
        except (OSError, ValueError, TypeError) as exc:
            detail["issues"].append(
                f"Run {record.get('run_id')} skipped: {type(exc).__name__}: {exc}")
            continue
        detail["verified_run_record_count"] += 1
        previous = seen_evaluations.get(evaluation_id)
        if previous is not None:
            duplicate_count += 1
            if (previous["metrics"] != verified_record["metrics"]
                    or previous["genome"] != verified_record["genome"]):
                conflicted_evaluations.add(evaluation_id)
                detail["issues"].append(
                    f"Duplicate evaluation {evaluation_id} has conflicting "
                    "metrics or genome")
            continue
        seen_evaluations[evaluation_id] = verified_record
        verified.append(verified_record)
    if conflicted_evaluations:
        verified = [
            record for record in verified
            if record["evaluation_id"] not in conflicted_evaluations
        ]
    detail["unique_evaluation_count"] = len(verified)
    detail["duplicate_cache_records_skipped"] = duplicate_count

    def metric_value(record, metric):
        return _finite_number(record["metrics"].get(metric))

    def best_by(metric, direction):
        candidates = [
            record for record in verified
            if metric_value(record, metric) is not None
        ]
        if not candidates:
            return None
        return (max if direction == "max" else min)(
            candidates, key=lambda record: (
                metric_value(record, metric), -record["proposal_index"]
                if direction == "max" else record["proposal_index"]))

    def attach(prefix, record, metric):
        if record is None:
            return
        detail[prefix] = metric_value(record, metric)
        detail[f"{prefix}_run_id"] = record["run_id"]
        detail[f"{prefix}_iteration"] = _proposal_iteration(
            record["proposal_index"], search_config)

    fitness_records = [
        record for record in verified
        if metric_value(record, "fitness") is not None
    ]
    best_fitness = min(
        fitness_records,
        key=lambda record: (
            metric_value(record, "fitness"), record["proposal_index"]),
        default=None)
    if best_fitness is not None:
        metrics = best_fitness["metrics"]
        detail.update(
            best_fitness=metric_value(best_fitness, "fitness"),
            best_fitness_run_id=best_fitness["run_id"],
            best_fitness_iteration=_proposal_iteration(
                best_fitness["proposal_index"], search_config),
            best_fitness_validation_loss=metric_value(best_fitness, "loss"),
            best_fitness_macro_f1=metric_value(best_fitness, "macro_f1"),
            best_fitness_accuracy=metric_value(best_fitness, "accuracy"),
            best_fitness_balanced_accuracy=metric_value(
                best_fitness, "balanced_accuracy"),
            best_fitness_parameters=metric_value(best_fitness, "parameters"),
            best_fitness_flops=metric_value(best_fitness, "flops"),
            best_fitness_genome=best_fitness["genome"],
        )
        components = metrics.get("fitness_components") or {}
        normalized = metrics.get("fitness_normalized_components") or {}
        detail["best_fitness_components"].update(
            macro_f1_contribution=_finite_number(components.get("macro_f1")),
            validation_loss_contribution=_finite_number(components.get("loss")),
            parameter_contribution=_finite_number(components.get("parameters")),
            flops_contribution=_finite_number(components.get("flops")),
            normalized_values={
                name: _finite_number(normalized.get(name))
                for name in ("macro_f1", "loss", "parameters", "flops")
            },
        )
        detail["sources"]["best_fitness_run_record"] = str(
            best_fitness["run_path"])
        detail["sources"]["best_fitness_metrics"] = str(
            best_fitness["metrics_path"])

    best_loss = best_by("loss", "min")
    if best_loss:
        attach("best_validation_loss", best_loss, "loss")
        detail["best_validation_loss_macro_f1"] = metric_value(
            best_loss, "macro_f1")
    best_f1 = best_by("macro_f1", "max")
    if best_f1:
        attach("best_macro_f1", best_f1, "macro_f1")
        detail["best_macro_f1_validation_loss"] = metric_value(best_f1, "loss")
    for metric, direction, prefix in (
            ("accuracy", "max", "best_accuracy"),
            ("balanced_accuracy", "max", "best_balanced_accuracy"),
            ("parameters", "min", "fewest_parameters"),
            ("flops", "min", "lowest_flops")):
        attach(prefix, best_by(metric, direction), metric)

    if detail["best_fitness"] is None and verified:
        detail["issues"].append(
            "Verified completed Evolution records do not contain fitness values")
    return detail


def _nas_and_pareto_detail(experiment_directory, journal, algorithm):
    detail = {
        "nas_early_stopping": None,
        "pareto": None,
    }
    if algorithm != "nsga2":
        return detail

    config = journal.get("early_stopping_config") or {}
    state = journal.get("early_stopping_state") or {}
    enabled = bool(config.get("enabled", state.get("early_stopping_enabled")))
    stop_reason = state.get("early_stopping_stop_reason")
    detail["nas_early_stopping"] = {
        "enabled": enabled,
        "monitor": config.get("metric", state.get("metric")),
        "patience_counter": state.get("patience_counter"),
        "patience": config.get("patience", state.get("patience")),
        "best_hypervolume": _finite_number(state.get("best_hypervolume")),
        "best_validation_macro_f1": _finite_number(
            state.get("global_best_macro_f1")),
        "minimum_iteration": config.get(
            "min_iterations", state.get("min_iterations")),
        "maximum_iteration": config.get(
            "max_iterations", state.get("configured_max_iterations")),
        "stop_reason": stop_reason,
        "status": (
            f"STOPPED: {stop_reason}" if stop_reason else
            ("ACTIVE" if enabled else "DISABLED")),
        "source": str(experiment_directory / "search_checkpoint.json"),
    }

    records = journal.get("records", [])
    for metric, direction in (
            ("macro_f1", "max"), ("loss", "min"),
            ("parameters", "min"), ("flops", "min")):
        values = [
            item for item in (_metric_record(metric, record) for record in records)
            if item is not None
        ]
        best = ((max(values, key=lambda item: item["value"])
                 if direction == "max" else
                 min(values, key=lambda item: item["value"]))
                if values else None)
        detail.setdefault("_optima", {})[metric] = best

    generations = journal.get("generations", [])
    archive = generations[-1].get("archive", []) if generations else []
    detail["pareto"] = {
        "archive_size": len(archive) if isinstance(archive, list) else None,
        "best_macro_f1": detail["_optima"].get("macro_f1"),
        "lowest_validation_loss": detail["_optima"].get("loss"),
        "fewest_parameters": detail["_optima"].get("parameters"),
        "lowest_flops": detail["_optima"].get("flops"),
        "source": str(experiment_directory / "search_checkpoint.json"),
    }
    detail.pop("_optima", None)
    return detail


def _active_training_detail(output_directory, status, experiment_directory,
                            journal, algorithm):
    detail = {
        "active_run_id": None,
        "genome": None,
        "completed_epochs": None,
        "maximum_epochs": None,
        "last_completed_epoch": None,
        "last_logged_epoch": None,
        "epoch_progress_source": None,
        "training_status": None,
        "best_validation": {
            "loss": None, "accuracy": None, "macro_f1": None,
            "balanced_accuracy": None, "epoch": None,
        },
        "latest_epoch": {
            "epoch": None, "train_loss": None, "validation_loss": None,
            "train_accuracy": None, "validation_accuracy": None,
            "validation_macro_f1": None, "validation_balanced_accuracy": None,
        },
        "cnn_early_stopping": {
            "enabled": None, "monitor": None, "mode": None, "counter": None,
            "patience": None, "best_metric": None, "min_delta": None,
            "status": None,
        },
        "learning_rate": {
            "current": None, "scheduler_monitor": None,
            "scheduler_patience": None, "scheduler_bad_epochs": None,
            "reduction_occurred": None,
        },
        "sources": {},
        "issues": [],
        "notes": [],
    }
    if experiment_directory is None or journal is None:
        detail["issues"].append("No readable search journal/run directory")
        return detail

    journal_path = experiment_directory / "search_checkpoint.json"
    pending = journal.get("pending") if isinstance(journal, dict) else None
    pending = pending if isinstance(pending, dict) else {}
    run_id = pending.get("run_id")
    run_directory = (
        experiment_directory / run_id if isinstance(run_id, str) else None)
    if run_directory is None or not run_directory.is_dir():
        running_runs = []
        for path in experiment_directory.glob("run_*/run.json"):
            try:
                if _read_json(path).get("status") == "running":
                    running_runs.append(path.parent)
            except (OSError, ValueError, AttributeError) as exc:
                detail["issues"].append(
                    f"Unable to read run record {path}: {type(exc).__name__}: {exc}")
        if len(running_runs) == 1:
            run_directory = running_runs[0]
            run_id = run_directory.name
            detail["issues"].append(
                "Journal has no pending run ID; active run was inferred from run.json")
        elif len(running_runs) > 1:
            detail["issues"].append(
                "Multiple run.json files are marked running; active candidate is ambiguous")
            return detail
        else:
            detail["issues"].append("Journal has no pending candidate")
            return detail

    run_path = run_directory / "run.json"
    detail["sources"]["run_record"] = str(run_path)
    detail["sources"]["journal"] = str(journal_path)
    try:
        run = _read_json(run_path)
    except (OSError, ValueError) as exc:
        detail["issues"].append(
            f"Unable to read active run.json: {type(exc).__name__}: {exc}")
        return detail
    if not isinstance(run, dict):
        detail["issues"].append("Active run.json is not a JSON object")
        return detail

    detail["active_run_id"] = run.get("id", run_id)
    detail["genome"] = run.get("genome") or pending.get("genome")
    detail["training_status"] = run.get("status")
    if run.get("id") != run_id or (
            pending.get("genome") is not None
            and run.get("genome") != pending.get("genome")):
        detail["issues"].append("Pending journal and active run.json disagree")

    config_path = experiment_directory / "config.yaml"
    config = {}
    if config_path.is_file():
        detail["sources"]["experiment_config"] = str(config_path)
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            config = loaded if isinstance(loaded, dict) else {}
        except (OSError, yaml.YAMLError) as exc:
            detail["issues"].append(
                f"Unable to read experiment config: {type(exc).__name__}: {exc}")
    training_config = config.get("training") or {}
    detail["maximum_epochs"] = training_config.get("epochs")

    history_rows = _read_epoch_history(run_directory, detail["issues"],
                                       detail["sources"])
    log_path = (status.get("log_files") or {}).get("runner")
    if not log_path:
        log_path = Path(output_directory) / "logs" / "runner.log"
    validation_logs, scheduler_changes = _read_active_training_log(
        log_path, run, detail["issues"], detail["sources"])
    if history_rows:
        history_rows.sort(key=lambda item: item.get("epoch") or -1)
        latest = history_rows[-1]
        detail["latest_epoch"] = {
            key: latest.get(key) for key in detail["latest_epoch"]
        }
        detail["last_completed_epoch"] = latest.get("epoch")
        detail["completed_epochs"] = latest.get("epoch")
        detail["last_logged_epoch"] = latest.get("epoch")
        detail["epoch_progress_source"] = latest.get("source")
        detail["sources"]["latest_epoch"] = latest.get("source")
    elif validation_logs:
        latest_log = validation_logs[-1]
        detail["last_logged_epoch"] = latest_log["epoch"]
        detail["epoch_progress_source"] = (
            "runner.log observation; checkpoint durability not inspected")
        detail["latest_epoch"].update(
            epoch=latest_log["epoch"],
            validation_loss=latest_log["validation_loss"])
        detail["sources"]["latest_epoch"] = latest_log["source"]
        detail["notes"].append(
            "Latest epoch metrics are incomplete in runner.log; unrecorded metrics are unavailable")
    elif run.get("epochs_completed") is not None:
        detail["completed_epochs"] = run["epochs_completed"]
        detail["last_completed_epoch"] = run["epochs_completed"]
        detail["last_logged_epoch"] = run["epochs_completed"]
        detail["epoch_progress_source"] = str(run_path)
        detail["notes"].append(
            "Run count is recorded, but epoch-level metric history is unavailable")
    elif run.get("status") == "running":
        detail["notes"].append(
            "No per-run epoch history or run-scoped validation log is available yet; "
            "epoch metrics have not been recorded")

    metrics_path = run_directory / "metrics.json"
    if metrics_path.is_file():
        detail["sources"]["metrics"] = str(metrics_path)
        try:
            metrics = _read_json(metrics_path)
            if isinstance(metrics, dict):
                detail["completed_epochs"] = (
                    detail["completed_epochs"] or metrics.get("total_epochs"))
                detail["last_completed_epoch"] = (
                    detail["last_completed_epoch"] or metrics.get("total_epochs"))
                detail["best_validation"] = {
                    "loss": _finite_number(metrics.get("loss")),
                    "accuracy": _finite_number(metrics.get("accuracy")),
                    "macro_f1": _finite_number(metrics.get("macro_f1")),
                    "balanced_accuracy": _finite_number(
                        metrics.get("balanced_accuracy")),
                    "epoch": metrics.get("best_epoch"),
                }
        except (OSError, ValueError, TypeError) as exc:
            detail["issues"].append(
                f"Unable to read active metrics.json: {type(exc).__name__}: {exc}")

    if history_rows:
        checkpoint_monitor = training_config.get(
            "checkpoint_monitor", "validation_macro_f1")
        checkpoint_key = (
            "validation_loss" if checkpoint_monitor == "validation_loss"
            else "validation_macro_f1")
        candidates = [
            item for item in history_rows
            if _finite_number(item.get(checkpoint_key)) is not None
        ]
        if candidates:
            best_row = min(
                candidates, key=lambda item: item[checkpoint_key]) \
                if checkpoint_key == "validation_loss" else max(
                    candidates, key=lambda item: item[checkpoint_key])
            detail["best_validation"] = {
                "loss": best_row.get("validation_loss"),
                "accuracy": best_row.get("validation_accuracy"),
                "macro_f1": best_row.get("validation_macro_f1"),
                "balanced_accuracy": best_row.get("validation_balanced_accuracy"),
                "epoch": best_row.get("epoch"),
            }
    elif validation_logs:
        latest_log = validation_logs[-1]
        detail["best_validation"]["loss"] = latest_log["best_validation_loss"]
        detail["best_validation"]["epoch"] = latest_log["checkpoint_epoch"]
        detail["sources"]["best_validation_loss"] = latest_log["source"]

    early_config = training_config.get("early_stopping") or {}
    early_enabled = bool(early_config.get("enabled", False))
    latest_log = validation_logs[-1] if validation_logs else {}
    latest_row = history_rows[-1] if history_rows else {}
    early_counter = latest_row.get(
        "early_stopping_counter", latest_log.get("early_stopping_counter"))
    early_patience = early_config.get(
        "patience", latest_row.get("early_stopping_patience",
                                   latest_log.get("early_stopping_patience")))
    early_best = latest_row.get(
        "early_stopping_best", latest_log.get("early_stopping_best"))
    detail["cnn_early_stopping"] = {
        "enabled": early_enabled,
        "monitor": early_config.get("monitor"),
        "mode": early_config.get("mode"),
        "counter": early_counter,
        "patience": early_patience,
        "best_metric": _finite_number(early_best),
        "min_delta": _finite_number(early_config.get("min_delta")),
        "status": (
            "DISABLED" if not early_enabled else
            ("ACTIVE" if run.get("status") == "running" else
             ("STOPPED" if run.get("early_stopped") else run.get("status")))),
        "source": (str(config_path) if config_path.is_file()
                   else str(run_path)),
    }

    scheduler = training_config.get("scheduler") or {}
    changed_from_history = any(
        row.get("learning_rate_changed") is True for row in history_rows)
    latest_lr = (
        latest_row.get("next_learning_rate", latest_row.get("learning_rate"))
        if history_rows else latest_log.get("next_learning_rate"))
    reduction_occurred = (
        True if scheduler_changes or changed_from_history else
        (False if validation_logs or history_rows else None))
    detail["learning_rate"] = {
        "current": _finite_number(latest_lr),
        "scheduler_monitor": scheduler.get("monitor"),
        "scheduler_patience": scheduler.get("patience"),
        "scheduler_bad_epochs": None,
        "reduction_occurred": reduction_occurred,
        "source": (
            detail["sources"].get("epoch_history")
            or detail["sources"].get("runner_log")),
    }
    detail["issues"] = list(dict.fromkeys(detail["issues"]))
    detail.update(_nas_and_pareto_detail(experiment_directory, journal, algorithm))
    return detail


def _find_experiment_directory(output_directory, status):
    output_directory = Path(output_directory).resolve()
    recorded = status.get("experiment_path")
    if recorded:
        path = Path(recorded).resolve()
        try:
            path.relative_to(output_directory)
        except ValueError:
            return None
        if (path / "experiment.json").is_file():
            return path
    experiments = list(output_directory.glob("study_*/experiment_*/experiment.json"))
    if not experiments:
        return None
    return max(experiments, key=lambda path: path.stat().st_mtime).parent


def _inspect_record(record, now):
    status_path = Path(record.get(
        "status_file", Path(record["output_directory"]) / "experiment_status.json"))
    result = {
        "experiment_id": record.get("experiment_id"),
        "algorithm": record.get("algorithm"),
        "output_directory": record.get("output_directory"),
        "status_file": str(status_path),
        "state": "unknown",
        "runner_status": None,
        "pid": record.get("pid"),
        "process_alive": False,
        "current_iteration": 0,
        "proposal_count": 0,
        "unique_architecture_count": 0,
        "cache_hit_count": 0,
        "completed_run_count": 0,
        "failed_run_count": 0,
        "running_run_count": 0,
        "experiment_path": None,
        "search_journal_path": None,
        "active_training": None,
        "nas_early_stopping": None,
        "pareto": None,
        "campaign": None,
        "issues": [],
    }
    try:
        status = _read_json(status_path)
    except (OSError, ValueError) as exc:
        result.update(state="inconsistent", issues=[
            f"Unable to read experiment status: {type(exc).__name__}: {exc}"])
        return result, []
    if not isinstance(status, dict):
        result.update(state="inconsistent", issues=["Experiment status is not a JSON object"])
        return result, []
    campaign_path = Path(record["output_directory"]) / "campaign_status.json"
    if campaign_path.is_file():
        try:
            campaign = _read_json(campaign_path)
            if isinstance(campaign, dict):
                result["campaign"] = {
                    "status": campaign.get("status"),
                    "current_algorithm": campaign.get("current_algorithm"),
                    "controller_pid": campaign.get("python_pid"),
                    "current_experiment_pid": campaign.get(
                        "current_experiment_pid"),
                    "execution_order": campaign.get("execution_order"),
                    "output_directory": campaign.get("output_directory"),
                }
        except (OSError, ValueError) as exc:
            result["issues"].append(
                f"Unable to read campaign status: {type(exc).__name__}: {exc}")

    runner_status = status.get("status")
    result["runner_status"] = runner_status
    result["algorithm"] = status.get("algorithm") or record.get("algorithm")
    result["pid"] = status.get("python_pid", record.get("pid"))
    expected_start = status.get("process_start_time") or record.get("process_start_time")
    process_alive = _same_process(result["pid"], expected_start)
    result["process_alive"] = process_alive

    experiment_directory = _find_experiment_directory(record["output_directory"], status)
    experiment_status = None
    experiment_metadata = None
    journal = None
    if experiment_directory:
        result["experiment_path"] = str(experiment_directory)
        experiment_file = experiment_directory / "experiment.json"
        try:
            experiment_metadata = _read_json(experiment_file, {})
            experiment_status = experiment_metadata.get("status")
        except (OSError, ValueError, AttributeError) as exc:
            result["issues"].append(
                f"Unable to read experiment journal metadata: {type(exc).__name__}: {exc}")

        journal_path = experiment_directory / "search_checkpoint.json"
        if journal_path.is_file():
            result["search_journal_path"] = str(journal_path)
            try:
                journal = _read_json(journal_path)
                records = journal.get("records", [])
                if not isinstance(records, list):
                    raise ValueError("search journal records must be a list")
                result.update(
                    current_iteration=int(journal.get("completed_iterations", 0)),
                    proposal_count=len(records),
                    unique_architecture_count=len({
                        entry.get("architecture_id") for entry in records
                        if isinstance(entry, dict) and entry.get("architecture_id")
                    }),
                    cache_hit_count=sum(
                        bool(entry.get("cache_hit")) for entry in records
                        if isinstance(entry, dict)),
                )
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                result["issues"].append(
                    f"Unable to read search journal: {type(exc).__name__}: {exc}")

        run_statuses = []
        for run_file in experiment_directory.glob("run_*/run.json"):
            try:
                run_record = _read_json(run_file, {})
                run_statuses.append(run_record.get("status"))
            except (OSError, ValueError, AttributeError) as exc:
                result["issues"].append(
                    f"Unable to read run record {run_file}: {type(exc).__name__}: {exc}")
        result.update(
            completed_run_count=run_statuses.count("completed"),
            failed_run_count=run_statuses.count("failed"),
            running_run_count=run_statuses.count("running"),
        )
        if isinstance(journal, dict):
            early_config = journal.get("early_stopping_config") or {}
            result["maximum_iterations"] = early_config.get(
                "max_iterations", early_config.get("configured_max_iterations"))
            result["active_training"] = _active_training_detail(
                record["output_directory"], status, experiment_directory,
                journal, status.get("algorithm") or record.get("algorithm"),
            )
            result["nas_early_stopping"] = result["active_training"].get(
                "nas_early_stopping")
            result["pareto"] = result["active_training"].get("pareto")

    if result["algorithm"] in {"evolution", "regularized_evolution"}:
        result["evolution"] = _evolution_detail(
            experiment_directory, journal, experiment_metadata)

    if runner_status in {"completed", "failed", "interrupted"}:
        state = runner_status
        if process_alive:
            result["issues"].append("Terminal runner status has a live matching process")
    elif runner_status == "running":
        if process_alive:
            state = "running"
        elif experiment_status in {"completed", "failed", "interrupted"}:
            state = experiment_status
            result["issues"].append(
                f"Runner status is running but experiment journal is {experiment_status}")
        elif status.get("exit_code") not in (None, 0):
            state = "failed"
            result["issues"].append("Runner process exited with a non-zero exit code")
        else:
            state = "interrupted"
            result["issues"].append("Runner status is running but its process is not alive")
    elif runner_status == "starting":
        if process_alive:
            state = "starting"
        else:
            started_at = status.get("started_at") or status.get("last_status_update")
            try:
                age = (now - datetime.fromisoformat(started_at)).total_seconds()
            except (TypeError, ValueError):
                age = 0
            if age >= 60:
                state = "failed"
                result["issues"].append("Runner exited or failed to start")
            else:
                state = "starting"
    elif runner_status == "planned":
        state = "planned"
        if process_alive:
            result["issues"].append("A live process exists while runner status is planned")
    else:
        state = "unknown"
        result["issues"].append(f"Unrecognized runner status: {runner_status!r}")

    if experiment_status in {"completed", "failed", "interrupted"} \
            and runner_status in {"completed", "failed", "interrupted"} \
            and experiment_status != runner_status:
        result["issues"].append(
            f"Runner status {runner_status} conflicts with experiment status "
            f"{experiment_status}")
    result["state"] = state

    process_generation = expected_start or status.get("started_at") or status.get("created_at")
    events = []
    if state in {"completed", "failed"}:
        event_type = state
        events.append({
            "event_type": event_type,
            "event_key": f"{record['registry_id']}|{event_type}|{process_generation}",
            "experiment_id": result["experiment_id"],
            "algorithm": result["algorithm"],
            "state": state,
            "output_directory": result["output_directory"],
            "message": f"{result['experiment_id']} ({result['algorithm']}) {state}",
        })
    if state == "interrupted" and not process_alive:
        for event_type, message in (
            ("process_exited", "Experiment process exited unexpectedly"),
            ("recovery_required", "Recovery may be required; explicit authorization is needed"),
        ):
            events.append({
                "event_type": event_type,
                "event_key": f"{record['registry_id']}|{event_type}|{process_generation}",
                "experiment_id": result["experiment_id"],
                "algorithm": result["algorithm"],
                "state": state,
                "output_directory": result["output_directory"],
                "message": message,
            })
    return result, events


def inspect_experiment(output_directory, now=None):
    """Inspect one experiment without writing state or generating notifications."""
    output_directory = Path(output_directory).resolve()
    status_path = output_directory / "experiment_status.json"
    try:
        status = _read_json(status_path, {})
    except (OSError, ValueError):
        status = {}
    if not isinstance(status, dict):
        status = {}
    record = {
        "registry_id": _registry_identity(output_directory),
        "experiment_id": status.get("experiment_id", output_directory.name),
        "algorithm": status.get("algorithm"),
        "output_directory": str(output_directory),
        "status_file": str(status_path),
        "pid": status.get("python_pid"),
        "process_start_time": status.get("process_start_time"),
    }
    return _inspect_record(record, now or datetime.now(timezone.utc))[0]


def registered_experiment_status(registry_path=DEFAULT_REGISTRY_PATH,
                                 output_directory=None, now=None):
    registry_path = Path(registry_path)
    registry = _read_registry(registry_path)
    requested = (_registry_identity(output_directory)
                 if output_directory is not None else None)
    snapshots = []
    for record in registry["experiments"]:
        if not isinstance(record, dict) or not record.get("output_directory"):
            continue
        if (requested is not None
                and _registry_identity(record["output_directory"]) != requested):
            continue
        snapshots.append(_inspect_record(
            record, now or datetime.now(timezone.utc))[0])
    if requested is not None and not snapshots:
        output = Path(output_directory).resolve()
        if (output / "experiment_status.json").is_file():
            snapshots.append(inspect_experiment(output, now))
    return snapshots


def local_history(registry_path=DEFAULT_REGISTRY_PATH,
                  monitor_directory=DEFAULT_MONITOR_DIRECTORY, limit=20):
    if limit < 1:
        raise ValueError("History limit must be positive")
    registry_path = Path(registry_path)
    registry = _read_registry(registry_path)
    log_path = Path(monitor_directory) / "monitoring.log"
    events = deque(maxlen=limit)
    if log_path.is_file():
        with log_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid monitoring history entry in {log_path}") from exc
    return {
        "experiments": [
            {
                "experiment_id": entry.get("experiment_id"),
                "algorithm": entry.get("algorithm"),
                "output_directory": entry.get("output_directory"),
                "configuration": entry.get("configuration"),
                "started_at": entry.get("started_at"),
                "monitoring_status": entry.get("monitoring_status"),
                "last_monitored_at": entry.get("last_monitored_at"),
            }
            for entry in registry["experiments"]
            if isinstance(entry, dict)
        ],
        "events": list(events),
    }


def _monitor_registry(registry_path, monitor_directory, now):
    monitor_directory = Path(monitor_directory)
    monitor_directory.mkdir(parents=True, exist_ok=True)
    registry_path = Path(registry_path)
    registry = _read_registry(registry_path)
    experiments = []
    candidate_events = []
    checked_at = now.isoformat()

    for record in registry["experiments"]:
        if (not isinstance(record, dict) or not record.get("registry_id")
                or not record.get("output_directory")):
            raise ValueError("Experiment registry contains an invalid entry")
        result, events = _inspect_record(record, now)
        experiments.append(result)
        candidate_events.extend(events)
        _update_monitoring_status(
            registry_path, record, result["state"], checked_at)

    state_path = monitor_directory / "notification_state.json"
    state = _read_json(state_path, {"version": 1, "notified_events": {}})
    if not isinstance(state, dict) or not isinstance(state.get("notified_events"), dict):
        raise ValueError(f"Invalid notification state: {state_path}")
    notifications = []
    for event in candidate_events:
        key = event["event_key"]
        if key not in state["notified_events"]:
            event["notified_at"] = checked_at
            notifications.append(event)
            state["notified_events"][key] = checked_at
    _atomic_write_json(state_path, state)

    report = {
        "checked_at": checked_at,
        "experiments": experiments,
        "notifications": notifications,
        "skipped": False,
    }
    _append_monitor_log(monitor_directory / "monitoring.log", report)
    return report


def monitor_registry(registry_path=DEFAULT_REGISTRY_PATH,
                     monitor_directory=DEFAULT_MONITOR_DIRECTORY, now=None):
    now = now or datetime.now(timezone.utc)
    monitor_directory = Path(monitor_directory)
    try:
        with file_lock(
                monitor_directory / "monitor.lock", blocking=False):
            return _monitor_registry(registry_path, monitor_directory, now)
    except MonitorAlreadyRunning:
        return {
            "checked_at": now.isoformat(),
            "experiments": [],
            "notifications": [],
            "skipped": True,
            "reason": "Another local monitor instance is already running.",
        }
