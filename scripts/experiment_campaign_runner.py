"""Run a restart-safe local campaign: NSGA-II first, then Regularized Evolution."""

import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path
import psutil
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIRECTORY))

from experiment_monitoring import (
    DEFAULT_REGISTRY_PATH,
    MonitorAlreadyRunning,
    file_lock,
    inspect_experiment,
)
from experiment_runner import (
    atomic_write_json,
    process_start_time,
    read_json,
    validate_request,
)
from nas.cache import file_hash, fingerprint, identities
from nas.config import load_config, resolve_config
from nas.data import loaders
import nas.experiment as nas_experiment
from nas.experiment import (
    CANDIDATE_EVALUATION_PROTOCOL,
    evaluation_dataset_config,
    evaluation_source_hashes,
    runtime_environment,
)
from nas.flops import FLOP_MODEL_VERSION
from nas.losses import resolve_loss
from nas.models import decode_architecture
from nas.provenance import search_data_fingerprint
from nas.search_space import Genome
from nas.training import seed_everything
from recovery_compatibility import RECOVERY_SOURCE_COMPATIBILITY_POLICIES


EXECUTION_ORDER = ("nsga2", "evolution")
TERMINAL_STATES = {"completed", "failed", "interrupted"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_legacy_process_absent(experiment_path):
    experiment_path = Path(experiment_path).resolve()
    output_directory = experiment_path.parent.parent
    pending_path = experiment_path / "search_checkpoint.json"
    journal = read_json(pending_path)
    pending = journal.get("pending") or {}
    pending_run = pending.get("run_id")
    old_pid = 4892
    try:
        old_process = psutil.Process(old_pid)
        if old_process.is_running() and old_process.name().casefold().startswith("python"):
            raise RuntimeError(f"Legacy NSGA-II PID {old_pid} is still running")
    except psutil.NoSuchProcess:
        pass

    target_fragments = tuple(
        str(value).casefold()
        for value in (experiment_path, output_directory, pending_run)
        if value
    )
    for process in psutil.process_iter(
            ["pid", "name", "exe", "cmdline", "ppid", "create_time"]):
        if process.info["pid"] == os.getpid():
            continue
        name = (process.info.get("name") or "").casefold()
        exe = (process.info.get("exe") or "").casefold()
        if not (name.startswith("python") or exe.endswith(("python.exe", "pythonw.exe"))):
            continue
        command = " ".join(process.info.get("cmdline") or []).casefold()
        if (".vscode\\extensions\\ms-python.black" in command
                or ".vscode\\extensions\\ms-python.pylance" in command):
            continue
        if any(fragment in command for fragment in target_fragments):
            raise RuntimeError(
                f"Python process {process.info['pid']} references the legacy experiment")
        raise RuntimeError(
            f"Cannot rule out duplicate legacy training process "
            f"{process.info['pid']}; refusing resume")


def _load_recovery_read_only(path):
    path = Path(path).resolve()
    try:
        envelope = torch.load(path, map_location="cpu", weights_only=True)
        payload = envelope["payload"]
        if (envelope.get("version") != 1 or not isinstance(payload, bytes)
                or hashlib.sha256(payload).hexdigest() != envelope.get("sha256")):
            raise ValueError("Training recovery checkpoint checksum mismatch")
        with tempfile.TemporaryDirectory(prefix="legonas-recovery-validation-") as directory:
            copied = Path(directory) / path.name
            shutil.copy2(path, copied)
            backup = path.with_name(path.name + ".bak")
            if backup.is_file():
                shutil.copy2(backup, copied.with_name(copied.name + ".bak"))
            from nas.training import load_training_recovery

            recovery = load_training_recovery(copied)
        if not isinstance(recovery, dict):
            raise ValueError("Training recovery payload is not a mapping")
        return recovery
    except (OSError, EOFError, RuntimeError, ValueError, KeyError, TypeError,
            pickle.UnpicklingError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid training recovery checkpoint: {path}: {exc}") from exc


def _pending_recovery_path(requested_path, expected_path):
    requested_path = Path(requested_path).resolve()
    expected_path = Path(expected_path).resolve()
    if requested_path == expected_path:
        return expected_path
    if requested_path.parent != expected_path.parent:
        raise ValueError(
            "Legacy recovery path must be in the experiment's evaluation-cache "
            "recovery directory")
    if not expected_path.is_file():
        raise FileNotFoundError(
            f"Pending candidate recovery is missing: {expected_path}")
    return expected_path


def validate_legacy_resume(experiment_path, nsga2_config_path, seed,
                           recovery_checkpoint):
    """Validate a legacy pending candidate without writing to experiment artifacts."""
    experiment_path = Path(experiment_path).resolve()
    output_directory = experiment_path.parent.parent
    if experiment_path.parent.parent != output_directory:
        raise ValueError("Legacy experiment is not nested under its output directory")
    state_path = experiment_path / "experiment.json"
    journal_path = experiment_path / "search_checkpoint.json"
    if not state_path.is_file() or not journal_path.is_file():
        raise FileNotFoundError("Legacy experiment metadata or search journal is missing")

    state = read_json(state_path)
    if (state.get("id") != experiment_path.name
            or state.get("study_id") != experiment_path.parent.name
            or state.get("algorithm") != "nsga2"
            or state.get("status") not in {"running", "interrupted"}):
        raise ValueError("Legacy experiment identity or status is incompatible")

    _assert_legacy_process_absent(experiment_path)

    config_path = experiment_path / "config.yaml"
    saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = validate_request(nsga2_config_path, "nsga2", seed)
    if saved_config != config:
        raise ValueError("Legacy experiment configuration differs from the requested YAML")
    if file_hash(config_path) != state.get("config_sha256"):
        raise ValueError("Legacy experiment config checksum does not match experiment metadata")
    if config["training"]["seed"] != seed or config["search"]["seed"] != seed:
        raise ValueError("Legacy experiment training/search seeds differ from the campaign")
    if not config["deterministic"]:
        raise ValueError("Legacy recovery requires deterministic algorithms")

    journal = read_json(journal_path)
    checksum = journal.pop("checksum", None)
    if not checksum or checksum != fingerprint(journal):
        raise ValueError("Legacy search journal checksum validation failed")
    journal["checksum"] = checksum
    if journal.get("version") != 1:
        raise ValueError("Unsupported legacy search journal version")
    if (journal.get("completed_iterations") != len(journal.get("generations", []))
            or not isinstance(journal.get("records"), list)
            or not isinstance(journal.get("pending"), dict)):
        raise ValueError("Legacy journal generations or pending proposal are inconsistent")

    torch_device = torch.device(config["device"])
    if torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Legacy experiment requests unavailable CUDA")
        if torch_device.index is None:
            torch_device = torch.device("cuda", torch.cuda.current_device())
    seed_everything(seed, config["deterministic"])
    environment = runtime_environment(torch_device)

    source_names = (
        "advanced_blocks.py", "cache.py", "checkpoint.py", "config.py", "data.py",
        "evaluation.py", "experiment.py", "flops.py", "losses.py", "medical.py",
        "models.py", "preprocessing.py", "provenance.py", "search_space.py",
        "training.py",
    )
    nas_root = Path(nas_experiment.__file__).parent
    sources = {name: file_hash(nas_root / name) for name in source_names}
    evaluation_sources = evaluation_source_hashes(nas_root)
    search_sources = {
        str(path.relative_to(nas_root)): file_hash(path)
        for path in sorted((nas_root / "optimization").glob("*.py"))
    }

    train_loader, val_loader = loaders(
        config["dataset"], int(config["training"]["seed"]))
    data_fingerprint = search_data_fingerprint(
        config["dataset"], train_loader, val_loader)
    expected_journal = {
        "config_sha256": state["config_sha256"],
        "environment": environment,
        "sources": sources,
        "search_sources": search_sources,
        "data_fingerprint": data_fingerprint,
    }
    if any(journal.get(key) != value for key, value in expected_journal.items()):
        raise ValueError("Legacy journal is incompatible with current code, data, or environment")
    options = config["search"]["early_stopping"]
    expected_early_stopping = {
        "enabled": options["enabled"],
        "min_iterations": options["min_iterations"],
        "patience": options["patience"],
        "min_delta": options["min_delta"],
        "max_iterations": config["search"]["iterations"],
        "population_size": config["search"]["population"],
        "metric": "hypervolume",
        "hypervolume_reference_point": list(config["fitness"]["pareto_reference"]),
    }
    if journal.get("early_stopping_config") != expected_early_stopping:
        raise ValueError("Legacy NAS early-stopping configuration differs from the campaign")
    if (not isinstance(journal.get("early_stopping_state"), dict)
            or journal["completed_iterations"] != len(journal["generations"])):
        raise ValueError("Legacy NAS early-stopping journal state is invalid")

    records = journal["records"]
    pending = journal["pending"]
    if not records or not pending.get("run_id") or not isinstance(pending.get("genome"), dict):
        raise ValueError("Legacy journal has no recoverable pending proposal")
    if len(records) >= config["search"]["budget"]:
        raise ValueError("Legacy search has no remaining proposal budget")

    for record in records:
        run_path = experiment_path / record["run_id"]
        run_state_path = run_path / "run.json"
        metrics_path = run_path / "metrics.json"
        model_path = run_path / "checkpoint.pt"
        if not all(path.is_file() for path in (run_state_path, metrics_path, model_path)):
            raise ValueError(f"Completed legacy run artifacts are missing: {run_path}")
        run_state = read_json(run_state_path)
        if (run_state.get("status") != "completed"
                or run_state.get("genome") != record.get("genome")
                or run_state.get("architecture_id") != record.get("architecture_id")
                or run_state.get("evaluation_id") != record.get("evaluation_id")
                or run_state.get("metrics_sha256") != file_hash(metrics_path)
                or run_state.get("checkpoint_sha256") != file_hash(model_path)
                or record.get("checkpoint_sha256") != file_hash(model_path)):
            raise ValueError(f"Completed legacy run is inconsistent: {run_path}")

    pending_run = experiment_path / pending["run_id"]
    pending_run_state_path = pending_run / "run.json"
    if not pending_run_state_path.is_file():
        raise FileNotFoundError(f"Pending legacy run record is missing: {pending_run_state_path}")
    pending_run_state = read_json(pending_run_state_path)
    if (pending_run_state.get("status") != "running"
            or pending_run_state.get("proposal_index") != len(records)
            or pending_run_state.get("genome") != pending["genome"]
            or pending_run_state.get("seed") != seed):
        raise ValueError("Pending legacy run record does not match the journal proposal")

    genome = Genome(**pending["genome"])
    loss_config = resolve_loss(
        config["dataset"], config["training"], train_loader,
        int(config["dataset"]["num_classes"]))
    architecture = decode_architecture(
        genome, int(config["dataset"]["num_classes"]), config["model"])
    architecture["implementation_sources"] = {
        name: sources[name] for name in ("models.py", "advanced_blocks.py")
    }
    protocol = {
        "evaluation_protocol": CANDIDATE_EVALUATION_PROTOCOL,
        "dataset": evaluation_dataset_config(config["dataset"]),
        "data_and_split_fingerprint": data_fingerprint,
        "training": config["training"],
        "effective_loss": loss_config,
        "seed": seed,
        "environment": environment,
        "sources": evaluation_sources,
        "flops_version": FLOP_MODEL_VERSION,
    }
    architecture_id, evaluation_id = identities(architecture, protocol)
    expected_recovery = (
        Path(state["cache_directory"]).resolve()
        / "recovery" / f"{evaluation_id}.pt"
    )
    recovery_checkpoint = _pending_recovery_path(
        recovery_checkpoint, expected_recovery)
    if not recovery_checkpoint.is_file():
        raise FileNotFoundError(f"Pending candidate recovery is missing: {recovery_checkpoint}")
    recovery = _load_recovery_read_only(recovery_checkpoint)
    if (recovery.get("version") != 1
            or recovery.get("identity") != evaluation_id
            or recovery.get("config") != config["training"]
            or recovery.get("loss_config") != loss_config):
        raise ValueError("Pending candidate recovery identity or configuration is incompatible")
    next_epoch = recovery.get("next_epoch")
    history = recovery.get("history")
    if (isinstance(next_epoch, bool) or not isinstance(next_epoch, int)
            or not isinstance(history, list) or len(history) != next_epoch
            or next_epoch < 1 or next_epoch >= config["training"]["epochs"]
            or not isinstance(recovery.get("optimizer"), dict)
            or not isinstance(recovery.get("scheduler"), dict)
            or not isinstance(recovery.get("model"), dict)
            or not isinstance(recovery.get("rng"), dict)):
        raise ValueError("Pending candidate recovery progress or training state is incomplete")

    return {
        "experiment_path": str(experiment_path),
        "output_directory": str(output_directory),
        "pending_run_id": pending["run_id"],
        "architecture_id": architecture_id,
        "evaluation_id": evaluation_id,
        "recovery_checkpoint": str(recovery_checkpoint),
        "completed_epochs": next_epoch,
        "next_epoch": next_epoch + 1,
        "completed_iterations": journal["completed_iterations"],
        "completed_proposals": len(records),
        "journal_checksum": checksum,
    }


def load_campaign_plan(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        plan = yaml.safe_load(stream)
    if not isinstance(plan, dict) or plan.get("version") != 1:
        raise ValueError(f"Unsupported campaign configuration: {path}")
    seed = plan.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Campaign seed must be an integer")
    if plan.get("execution_order") != list(EXECUTION_ORDER):
        raise ValueError("Campaign order must be NSGA-II followed by Evolution")
    experiments = plan.get("experiments")
    if not isinstance(experiments, dict) or set(experiments) != set(EXECUTION_ORDER):
        raise ValueError("Campaign must define exactly NSGA-II and Evolution")
    configs = {}
    for algorithm in EXECUTION_ORDER:
        entry = experiments[algorithm]
        if not isinstance(entry, dict):
            raise ValueError(f"Campaign entry for {algorithm} must be a mapping")
        if entry.get("output_directory") != algorithm:
            raise ValueError(
                f"Campaign output directory for {algorithm} must be '{algorithm}'")
        config_path = (path.parent / entry.get("config", "")).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Campaign config for {algorithm} does not exist: {config_path}")
        configs[algorithm] = config_path
    return {
        "path": str(path),
        "sha256": _file_sha256(path),
        "seed": seed,
        "execution_order": list(EXECUTION_ORDER),
        "configs": configs,
    }


def _campaign_spec(evolution_config, nsga2_config, output_dir, seed,
                   python_exe, registry_path, campaign_plan=None,
                   legacy_nsga2_experiment=None,
                   legacy_recovery_checkpoint=None):
    configs = {
        "nsga2": Path(nsga2_config).resolve(),
        "evolution": Path(evolution_config).resolve(),
    }
    spec = {
        "version": 1,
        "seed": seed,
        "execution_order": list(EXECUTION_ORDER),
        "configs": {
            algorithm: {
                "path": str(path),
                "sha256": _file_sha256(path),
            }
            for algorithm, path in configs.items()
        },
        "output_directory": str(Path(output_dir).resolve()),
        "python_executable": str(Path(python_exe).resolve()),
        "registry_path": str(Path(registry_path).resolve()),
        "legacy_nsga2_experiment": (
            str(Path(legacy_nsga2_experiment).resolve())
            if legacy_nsga2_experiment else None),
        "legacy_recovery_checkpoint": (
            str(Path(legacy_recovery_checkpoint).resolve())
            if legacy_recovery_checkpoint else None),
        "campaign_plan": ({
            "path": campaign_plan["path"],
            "sha256": campaign_plan["sha256"],
            "execution_order": campaign_plan["execution_order"],
        } if campaign_plan else None),
    }
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    spec["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return spec


def _new_steps(spec):
    steps = [
        {
            "algorithm": algorithm,
            "config": spec["configs"][algorithm]["path"],
            "config_sha256": spec["configs"][algorithm]["sha256"],
            "output_directory": str(
                Path(spec["output_directory"]) / algorithm),
            "status": "planned",
            "launch_count": 0,
            "resume_count": 0,
            "attempt_count": 0,
            "started_at": None,
            "finished_at": None,
            "python_pid": None,
            "process_start_time": None,
            "exit_code": None,
            "experiment_path": None,
            "summary_path": None,
            "error_details": None,
        }
        for algorithm in EXECUTION_ORDER
    ]
    legacy_experiment = spec.get("legacy_nsga2_experiment")
    if legacy_experiment:
        steps[0].update(
            output_directory=str(Path(spec["output_directory"]).resolve()),
            experiment_path=legacy_experiment,
            legacy_adoption=True,
        )
    return steps


def _write_status(path, status):
    status["last_status_update"] = utc_now()
    atomic_write_json(path, status)


def _new_campaign_status(output_dir, seed, spec):
    now = utc_now()
    return {
        "campaign_id": output_dir.name,
        "campaign_fingerprint": spec["fingerprint"],
        "execution_order": list(EXECUTION_ORDER),
        "seed": seed,
        "status": "starting",
        "python_pid": os.getpid(),
        "process_start_time": process_start_time(os.getpid()),
        "controller_runs": [{
            "pid": os.getpid(),
            "process_start_time": process_start_time(os.getpid()),
            "started_at": now,
        }],
        "created_at": now,
        "started_at": now,
        "last_status_update": now,
        "output_directory": str(output_dir),
        "logs": {},
        "current_algorithm": None,
        "current_experiment_pid": None,
        "steps": _new_steps(spec),
        "exit_code": None,
        "error_details": None,
    }


def _validate_output_directory(output_dir, resume, legacy_nsga2_experiment=None):
    status_path = output_dir / "campaign_status.json"
    config_path = output_dir / "campaign_config.json"
    if not output_dir.exists():
        return None
    entries = {item.name for item in output_dir.iterdir()}
    allowed = {
        "campaign_status.json", "campaign_config.json", "campaign.lock",
        "logs", "nsga2", "evolution",
    }
    if legacy_nsga2_experiment:
        legacy_experiment = Path(legacy_nsga2_experiment).resolve()
        if legacy_experiment.parent.parent.resolve() != output_dir.resolve():
            raise ValueError(
                "Legacy campaign output must be the existing NSGA-II output root")
        allowed.update({
            ".evaluation_cache", legacy_experiment.parent.name,
            "experiment_status.json", "runner_summary.json",
        })
        studies = {path.name for path in output_dir.glob("study_*") if path.is_dir()}
        if studies != {legacy_experiment.parent.name}:
            raise FileExistsError(
                "Legacy output must contain only the selected NSGA-II study")
        if not (legacy_experiment / "experiment.json").is_file():
            raise FileNotFoundError(
                f"Legacy experiment does not exist: {legacy_experiment}")
        if not (output_dir / ".evaluation_cache").is_dir():
            raise FileNotFoundError("Legacy evaluation cache directory is missing")
        study_experiments = list(legacy_experiment.parent.glob("experiment_*"))
        if study_experiments != [legacy_experiment]:
            raise FileExistsError(
                "Legacy study contains another experiment; refusing ambiguous adoption")
    unexpected = {
        name for name in entries - allowed
        if not re.fullmatch(r"\.campaign_status_[0-9a-f]{32}\.(?:tmp|bak)", name)
        and not re.fullmatch(r"\.campaign_status\.json\.[A-Za-z0-9_-]+\.tmp", name)
    }
    if unexpected:
        raise FileExistsError(
            f"Campaign output contains unrecognized files: {sorted(unexpected)}")
    if not resume:
        if config_path.exists():
            raise FileExistsError(
                "Campaign output already has a configuration; use --resume "
                "to continue it")
        if status_path.exists():
            previous = read_json(status_path)
            if previous.get("status") != "planned":
                raise FileExistsError(
                    f"Campaign status is {previous.get('status')!r}; use --resume")
        if "nsga2" in entries or "evolution" in entries:
            raise FileExistsError(
                "Campaign already has step output; use --resume")
    elif not status_path.is_file():
        raise FileNotFoundError(
            f"Cannot resume without campaign status: {status_path}")
    return status_path


def _mark_legacy_runner_interrupted(experiment_path, nsga2_config_path, seed,
                                    validation):
    experiment_path = Path(experiment_path).resolve()
    output_directory = experiment_path.parent.parent
    status_path = output_directory / "experiment_status.json"
    previous = read_json(status_path) if status_path.is_file() else {}
    if previous:
        if (previous.get("algorithm") not in (None, "nsga2")
                or previous.get("seed") not in (None, seed)
                or previous.get("experiment_path") not in (
                    None, str(experiment_path))):
            raise ValueError(
                "Existing legacy runner status belongs to a different experiment")
        if previous.get("status") == "completed":
            raise ValueError("Legacy runner status is already completed")
    now = utc_now()
    atomic_write_json(status_path, {
        **previous,
        "experiment_id": output_directory.name,
        "algorithm": "nsga2",
        "seed": seed,
        "configuration_path": str(Path(nsga2_config_path).resolve()),
        "python_pid": None,
        "process_start_time": None,
        "status": "interrupted",
        "created_at": previous.get("created_at", now),
        "started_at": previous.get("started_at", now),
        "last_status_update": now,
        "finished_at": now,
        "current_iteration": validation["completed_iterations"],
        "proposal_count": validation["completed_proposals"],
        "completed_run_count": validation["completed_proposals"],
        "failed_run_count": 0,
        "experiment_path": str(experiment_path),
        "output_directory": str(output_directory),
        "log_files": previous.get("log_files", {
            "stdout": None,
            "stderr": None,
            "runner": str(output_directory / "logs" / "runner.log"),
        }),
        "exit_code": 130,
        "error_details": (
            "Legacy runner adopted after process absence, journal integrity, "
            "and candidate recovery validation."),
        "legacy_recovery_validation": {
            "pending_run_id": validation["pending_run_id"],
            "recovery_checkpoint": validation["recovery_checkpoint"],
            "completed_epochs": validation["completed_epochs"],
            "next_epoch": validation["next_epoch"],
            "journal_checksum": validation["journal_checksum"],
        },
    })


def _find_step_experiment(step):
    output = Path(step["output_directory"]).resolve()
    status_path = output / "experiment_status.json"
    if status_path.is_file():
        status = read_json(status_path)
        recorded = status.get("experiment_path")
        if recorded:
            experiment = Path(recorded).resolve()
            try:
                experiment.relative_to(output)
            except ValueError as exc:
                raise ValueError(
                    "Campaign step experiment path is outside its output directory") from exc
            if (experiment / "experiment.json").is_file():
                return experiment
    matches = list(output.glob("study_*/experiment_*/experiment.json"))
    if len(matches) > 1:
        raise ValueError(
            f"Multiple experiments found in campaign step output: {output}")
    return matches[0].parent if matches else None


def _verify_completed_step(step, seed):
    output = Path(step["output_directory"]).resolve()
    status_path = output / "experiment_status.json"
    if not status_path.is_file():
        raise ValueError(f"Missing runner status: {status_path}")
    status = read_json(status_path)
    if (status.get("status") != "completed" or status.get("exit_code") != 0
            or status.get("algorithm") != step["algorithm"]
            or status.get("seed") != seed):
        raise ValueError(
            f"{step['algorithm']} runner status is not a successful matching run")
    experiment = _find_step_experiment(step)
    if experiment is None:
        raise ValueError(f"No recorded experiment exists in {output}")
    state = read_json(experiment / "experiment.json")
    if (not isinstance(state, dict) or state.get("status") != "completed"
            or state.get("algorithm") != step["algorithm"]):
        raise ValueError("Final experiment metadata is not marked completed")

    summary_path = experiment / "summary.json"
    journal_path = experiment / "search_checkpoint.json"
    results_path = experiment / "results.csv"
    runner_summary_path = output / "runner_summary.json"
    for path in (summary_path, journal_path, results_path, runner_summary_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty completed output: {path}")
    summary = read_json(summary_path)
    runner_summary = read_json(runner_summary_path)
    journal = read_json(journal_path)
    if not isinstance(summary, dict) or not isinstance(runner_summary, dict) \
            or not isinstance(journal, dict):
        raise ValueError("Completed experiment outputs must contain JSON objects")
    checksum = journal.get("checksum")
    payload = {key: value for key, value in journal.items() if key != "checksum"}
    from nas.cache import fingerprint

    if not checksum or checksum != fingerprint(payload):
        raise ValueError("Search journal checksum validation failed")
    records = journal.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Completed search journal has no proposal records")
    if summary.get("evaluations") != len(records):
        raise ValueError("Summary evaluation count does not match the search journal")
    if summary.get("completed_iterations") != journal.get("completed_iterations"):
        raise ValueError("Summary iteration count does not match the search journal")
    runner_search_summary = runner_summary.get("search_summary")
    if not isinstance(runner_search_summary, dict):
        raise ValueError("Runner summary is missing its search summary")
    if (runner_summary.get("status") != "completed"
            or runner_summary.get("exit_code") != 0
            or runner_search_summary.get("evaluations")
            != summary["evaluations"]):
        raise ValueError("Runner summary does not match the completed experiment")
    with results_path.open(encoding="utf-8", newline="") as stream:
        result_count = sum(1 for _ in csv.DictReader(stream))
    if result_count != len(records):
        raise ValueError("Results CSV count does not match the search journal")
    return experiment, summary_path, summary


def _set_step_progress(step, snapshot):
    step["experiment_path"] = snapshot.get("experiment_path")
    step["last_monitor_issues"] = snapshot.get("issues", [])


def _inspect_campaign_step(step):
    output = Path(step["output_directory"])
    status_path = output / "experiment_status.json"
    if not status_path.is_file():
        pid = step.get("python_pid")
        started = step.get("process_start_time")
        if isinstance(pid, int) and not isinstance(pid, bool) and started:
            try:
                process = psutil.Process(pid)
                expected_start = datetime.fromisoformat(started).timestamp()
                if abs(process.create_time() - expected_start) < 2.0:
                    return {
                        "state": "starting",
                        "process_alive": True,
                        "pid": pid,
                        "experiment_path": None,
                        "issues": [],
                    }
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                pass
            except (psutil.Error, TypeError, ValueError) as exc:
                return {
                    "state": "inconsistent",
                    "process_alive": False,
                    "pid": pid,
                    "experiment_path": None,
                    "issues": [
                        f"Unable to validate campaign child process identity: {exc}"
                    ],
                }
        if step.get("status") in {"starting", "running"} and pid:
            return {
                "state": "interrupted",
                "process_alive": False,
                "pid": pid,
                "experiment_path": None,
                "issues": [
                    "Recorded campaign child exited before writing experiment status"
                ],
            }
        unexpected = []
        if output.exists():
            unexpected = [
                item.name for item in output.iterdir()
                if item.name != "logs"
                and not re.fullmatch(
                    r"\.experiment_status_[0-9a-f]{32}\.(?:tmp|bak)",
                    item.name)
                and not re.fullmatch(
                    r"\.experiment_status\.json\.[A-Za-z0-9_-]+\.tmp",
                    item.name)
            ]
        if unexpected:
            return {
                "state": "inconsistent",
                "process_alive": False,
                "pid": None,
                "experiment_path": None,
                "issues": ["Campaign step has experiment output but no runner status"],
            }
        return {
            "state": "planned",
            "process_alive": False,
            "pid": None,
            "experiment_path": None,
            "issues": [],
        }
    snapshot = inspect_experiment(output)
    pid = step.get("python_pid")
    started = step.get("process_start_time")
    if isinstance(pid, int) and not isinstance(pid, bool) and started:
        try:
            process = psutil.Process(pid)
            expected_start = datetime.fromisoformat(started).timestamp()
            step_process_alive = (
                process.is_running()
                and abs(process.create_time() - expected_start) < 2.0)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            step_process_alive = False
        except (psutil.Error, TypeError, ValueError) as exc:
            snapshot["issues"].append(
                f"Unable to validate campaign child process identity: {exc}")
            step_process_alive = False
        if step_process_alive and not snapshot.get("process_alive"):
            snapshot["pid"] = pid
            snapshot["process_alive"] = True
            if snapshot.get("state") in TERMINAL_STATES:
                snapshot["issues"].append(
                    "Runner status is terminal but the recorded campaign child is still alive")
                snapshot["state"] = "running"
    return snapshot


def _prepare_resume(step, snapshot):
    if snapshot.get("process_alive"):
        raise RuntimeError("Cannot resume a campaign step while its process is alive")
    experiment = _find_step_experiment(step)
    status_path = Path(step["output_directory"]) / "experiment_status.json"
    if experiment is None:
        if status_path.is_file():
            status = read_json(status_path)
            status.update(
                status="planned",
                python_pid=None,
                process_start_time=None,
                finished_at=None,
                exit_code=None,
                error_details=None,
                last_status_update=utc_now(),
            )
            atomic_write_json(status_path, status)
        return None

    status = read_json(status_path)
    if status.get("status") in {"starting", "running"}:
        status.update(
            status="interrupted",
            finished_at=utc_now(),
            exit_code=130,
            error_details=(
                "Campaign resume authorized after the local monitor confirmed "
                "that the recorded process is no longer alive."),
            last_status_update=utc_now(),
        )
        atomic_write_json(status_path, status)
    return experiment


def _launch_step(step, status, status_path, seed, python_exe, registry_path,
                 resume_experiment=None, recovery_source_compatibility=None):
    output = Path(step["output_directory"])
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stdout_path = logs / "runner.stdout.log"
    stderr_path = logs / "runner.stderr.log"
    command = [
        python_exe, str(SCRIPTS_DIRECTORY / "experiment_runner.py"),
        "--config", step["config"],
        "--output-dir", str(output),
        "--algorithm", step["algorithm"],
        "--seed", str(seed),
        "--registry", str(registry_path),
        "--stdout-log", str(stdout_path),
        "--stderr-log", str(stderr_path),
    ]
    if resume_experiment is not None:
        command.extend(["--resume-experiment", str(resume_experiment)])
    if recovery_source_compatibility is not None:
        command.extend([
            "--recovery-source-compatibility",
            recovery_source_compatibility,
        ])

    now = utc_now()
    step["status"] = "starting"
    step["attempt_count"] = int(step.get("attempt_count", 0)) + 1
    if resume_experiment is None:
        step["launch_count"] = int(step.get("launch_count", 0)) + 1
    else:
        step["resume_count"] = int(step.get("resume_count", 0)) + 1
        step["resume_started_at"] = now
    step["started_at"] = step.get("started_at") or now
    step["last_attempt_started_at"] = now
    step["error_details"] = None
    status.update(
        status="running",
        current_algorithm=step["algorithm"],
        current_experiment_pid=None,
        exit_code=None,
        error_details=None,
    )
    _write_status(status_path, status)
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(
            command, cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr,
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP
                           if os.name == "nt" else 0))
    try:
        started = process_start_time(process.pid)
    except (OSError, ValueError, psutil.Error):
        started = None
    step.update(
        status="running",
        python_pid=process.pid,
        process_start_time=started,
    )
    status["current_experiment_pid"] = process.pid
    _write_status(status_path, status)
    return process


def _reconcile_child_exit(step, exit_code, seed):
    snapshot = _inspect_campaign_step(step)
    _set_step_progress(step, snapshot)
    if exit_code == 0:
        try:
            experiment, summary_path, summary = _verify_completed_step(step, seed)
        except (OSError, ValueError, TypeError, csv.Error) as exc:
            snapshot["state"] = "failed"
            snapshot.setdefault("issues", []).append(
                f"Child exited successfully but completion validation failed: {exc}")
            return snapshot
        snapshot.update(
            state="completed",
            experiment_path=str(experiment),
            summary_path=str(summary_path),
            summary=summary,
        )
        return snapshot

    details = (
        snapshot.get("runner_status"),
        snapshot.get("experiment_status"),
    )
    if (exit_code == 130
            and snapshot.get("state") == "interrupted"
            and "completed" not in details):
        return snapshot

    snapshot["state"] = "failed"
    snapshot.setdefault("issues", []).append(
        f"Experiment runner exited with non-zero code {exit_code}")
    return snapshot


def _watch_step(step, status, status_path, process, poll_interval, seed):
    while True:
        snapshot = _inspect_campaign_step(step)
        _set_step_progress(step, snapshot)
        status["current_experiment_pid"] = snapshot.get("pid")

        if process is not None:
            exit_code = process.poll()
            if exit_code is not None:
                exit_code = process.wait()
                snapshot = _reconcile_child_exit(step, exit_code, seed)
                _set_step_progress(step, snapshot)
                return snapshot, exit_code

            # A terminal file may belong to the adopted run before this child
            # has published its own starting/running status. The child process
            # is authoritative for liveness until it exits.
            _write_status(status_path, status)
            time.sleep(poll_interval)
            continue

        if snapshot["state"] in TERMINAL_STATES:
            while snapshot.get("process_alive"):
                time.sleep(poll_interval)
                snapshot = _inspect_campaign_step(step)
                _set_step_progress(step, snapshot)
            return snapshot, None
        _write_status(status_path, status)
        time.sleep(poll_interval)


def _set_campaign_failure(status, status_path, step, state, exit_code, details):
    step.update(status=state, finished_at=utc_now(), exit_code=exit_code,
                error_details=details)
    status.update(
        status="interrupted" if state == "interrupted" else "failed",
        current_experiment_pid=None,
        finished_at=utc_now(),
        exit_code=exit_code if exit_code is not None else 1,
        error_details=details,
    )
    _write_status(status_path, status)
    return 130 if status["status"] == "interrupted" else 1


def _run_step(step, status, status_path, seed, python_exe, registry_path,
              poll_interval, resume_experiment=None,
              recovery_source_compatibility=None):
    try:
        process = _launch_step(
            step, status, status_path, seed, python_exe, registry_path,
            resume_experiment, recovery_source_compatibility)
        snapshot, exit_code = _watch_step(
            step, status, status_path, process, poll_interval, seed)
    except KeyboardInterrupt:
        step.update(status="interrupted", finished_at=utc_now(),
                    error_details="Campaign controller received KeyboardInterrupt")
        status.update(
            status="interrupted",
            finished_at=utc_now(),
            exit_code=130,
            error_details=(
                "Campaign controller was interrupted; the independent experiment "
                "process was not terminated."),
        )
        _write_status(status_path, status)
        return 130
    except Exception:
        details = traceback.format_exc()
        return _set_campaign_failure(
            status, status_path, step, "failed", 1, details)

    if snapshot["state"] == "completed":
        if exit_code != 0:
            return _set_campaign_failure(
                status, status_path, step, "failed", exit_code,
                f"Runner exited with code {exit_code} after reporting completion.")
        try:
            experiment, summary_path, summary = _verify_completed_step(step, seed)
        except (OSError, ValueError, TypeError, csv.Error) as exc:
            return _set_campaign_failure(
                status, status_path, step, "failed", 1,
                f"Completed output integrity check failed: {exc}")
        step.update(
            status="completed",
            finished_at=utc_now(),
            exit_code=0,
            experiment_path=str(experiment),
            summary_path=str(summary_path),
            summary=summary,
            error_details=None,
        )
        status.update(current_experiment_pid=None, error_details=None)
        _write_status(status_path, status)
        return None

    state = snapshot["state"]
    if state not in {"failed", "interrupted"}:
        state = "failed"
    details = (
        snapshot.get("issues", [])
        or [f"Experiment ended in state {state!r}"])
    return _set_campaign_failure(
        status, status_path, step, state, exit_code,
        "; ".join(details))


def _validate_previous_steps(status, seed):
    seen_incomplete = False
    for step in status["steps"]:
        if step["status"] != "completed":
            seen_incomplete = True
            continue
        if seen_incomplete:
            raise ValueError("A later campaign step is completed before an earlier step")
        experiment, summary_path, summary = _verify_completed_step(step, seed)
        step.update(
            experiment_path=str(experiment),
            summary_path=str(summary_path),
            summary=summary,
        )


def _run_campaign_locked(evolution_config, nsga2_config, output_dir, seed,
                         python_exe, registry_path, resume, poll_interval,
                         stdout_log=None, stderr_log=None, campaign_plan=None,
                         legacy_nsga2_experiment=None,
                         legacy_recovery_checkpoint=None,
                         recovery_source_compatibility=None):
    if recovery_source_compatibility is not None and not resume:
        raise ValueError(
            "Recovery source compatibility can only be used with campaign resume")
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "campaign_status.json"
    config_path = output_dir / "campaign_config.json"

    evolution_config = Path(evolution_config).resolve()
    nsga2_config = Path(nsga2_config).resolve()
    python_exe = str(Path(python_exe).resolve())
    registry_path = Path(registry_path).resolve()
    if not Path(python_exe).is_file():
        raise FileNotFoundError(f"Python executable not found: {python_exe}")
    if not evolution_config.is_file() or not nsga2_config.is_file():
        raise FileNotFoundError("Both campaign configuration files must exist")
    validate_request(nsga2_config, "nsga2", seed)
    validate_request(evolution_config, "evolution", seed)
    spec = _campaign_spec(
        evolution_config, nsga2_config, output_dir, seed,
        python_exe, registry_path, campaign_plan,
        legacy_nsga2_experiment, legacy_recovery_checkpoint)
    _validate_output_directory(
        output_dir, resume, legacy_nsga2_experiment)

    legacy_experiment = (
        Path(legacy_nsga2_experiment).resolve()
        if legacy_nsga2_experiment else None)
    legacy_validation = None
    if legacy_experiment:
        legacy_state = read_json(legacy_experiment / "experiment.json")
        if legacy_state.get("status") != "completed":
            if not legacy_recovery_checkpoint:
                raise ValueError(
                    "Legacy adoption requires the explicit candidate recovery checkpoint")
            legacy_validation = validate_legacy_resume(
                legacy_experiment, nsga2_config, seed,
                legacy_recovery_checkpoint)

    if config_path.is_file():
        saved_spec = read_json(config_path)
        if saved_spec.get("fingerprint") != spec["fingerprint"]:
            raise ValueError(
                "Campaign configuration, seed, output, registry, or interpreter "
                "differs from the saved campaign")
    elif resume and status_path.is_file():
        previous = read_json(status_path)
        if previous.get("status") != "planned":
            raise ValueError("Campaign configuration is missing; safe resume is impossible")
        atomic_write_json(config_path, spec)
    else:
        atomic_write_json(config_path, spec)

    if resume and status_path.is_file():
        status = read_json(status_path)
        if status.get("status") == "completed":
            print(json.dumps(status, sort_keys=True))
            return 0
        if status.get("execution_order") != list(EXECUTION_ORDER):
            raise ValueError("Saved campaign execution order is incompatible")
        if ([step.get("algorithm") for step in status.get("steps", [])]
                != list(EXECUTION_ORDER)):
            raise ValueError("Saved campaign step records are incomplete")
        _validate_previous_steps(status, seed)
        status.setdefault("controller_runs", []).append({
            "pid": os.getpid(),
            "process_start_time": process_start_time(os.getpid()),
            "started_at": utc_now(),
            "stdout": str(stdout_log) if stdout_log else None,
            "stderr": str(stderr_log) if stderr_log else None,
        })
        status["python_pid"] = os.getpid()
        status["process_start_time"] = process_start_time(os.getpid())
        status["status"] = "running"
        status["error_details"] = None
        status["exit_code"] = None
    else:
        status = _new_campaign_status(output_dir, seed, spec)
    status["campaign_fingerprint"] = spec["fingerprint"]
    status["execution_order"] = list(EXECUTION_ORDER)
    status["registry_path"] = str(registry_path)
    status["config_path"] = str(config_path)
    status["campaign_plan_path"] = (
        campaign_plan["path"] if campaign_plan else None)
    if recovery_source_compatibility is not None:
        evolution_step = next(
            step for step in status["steps"]
            if step.get("algorithm") == "evolution")
        nsga2_steps = [
            step for step in status["steps"]
            if step.get("algorithm") == "nsga2"
        ]
        if (evolution_step.get("status") not in {"failed", "interrupted"}
                or any(step.get("status") != "completed" for step in nsga2_steps)):
            raise ValueError(
                "Recovery source compatibility requires a failed/interrupted "
                "Evolution step and a completed NSGA-II step")
        status["recovery_source_compatibility_policy"] = (
            recovery_source_compatibility)
    if stdout_log or stderr_log:
        status["logs"] = {
            "stdout": str(stdout_log) if stdout_log else None,
            "stderr": str(stderr_log) if stderr_log else None,
        }
        status["controller_runs"][-1].update(
            stdout=str(stdout_log) if stdout_log else None,
            stderr=str(stderr_log) if stderr_log else None)
    if legacy_experiment:
        nsga_step = status["steps"][0]
        if nsga_step.get("status") != "completed":
            saved_experiment = nsga_step.get("experiment_path")
            if (saved_experiment
                    and Path(saved_experiment).resolve() != legacy_experiment):
                raise ValueError(
                    "Saved campaign NSGA-II path differs from the requested legacy experiment")
            nsga_step.update(
                output_directory=str(output_dir),
                experiment_path=str(legacy_experiment),
                legacy_adoption=True,
            )
        if legacy_validation:
            nsga_step.update(
                status="interrupted",
                recovery_validation=legacy_validation,
            )
    _write_status(status_path, status)
    if legacy_validation:
        _mark_legacy_runner_interrupted(
            legacy_experiment, nsga2_config, seed, legacy_validation)

    for step in status["steps"]:
        if step.get("algorithm") not in EXECUTION_ORDER:
            raise ValueError("Saved campaign step algorithm is invalid")
        if step["status"] == "completed":
            try:
                experiment, summary_path, summary = _verify_completed_step(step, seed)
            except (OSError, ValueError, TypeError, csv.Error) as exc:
                return _set_campaign_failure(
                    status, status_path, step, "failed", 1,
                    f"Completed output integrity check failed: {exc}")
            step.update(
                experiment_path=str(experiment),
                summary_path=str(summary_path),
                summary=summary,
            )
            continue

        status["current_algorithm"] = step["algorithm"]
        snapshot = _inspect_campaign_step(step)
        _set_step_progress(step, snapshot)
        if snapshot["state"] == "completed":
            while snapshot.get("process_alive"):
                time.sleep(poll_interval)
                snapshot = _inspect_campaign_step(step)
                _set_step_progress(step, snapshot)
            try:
                experiment, summary_path, summary = _verify_completed_step(step, seed)
            except (OSError, ValueError, TypeError, csv.Error) as exc:
                return _set_campaign_failure(
                    status, status_path, step, "failed", 1,
                    f"Completed output integrity check failed: {exc}")
            step.update(
                status="completed",
                finished_at=step.get("finished_at") or utc_now(),
                exit_code=0,
                experiment_path=str(experiment),
                summary_path=str(summary_path),
                summary=summary,
            )
            status.update(current_experiment_pid=None, error_details=None)
            _write_status(status_path, status)
            continue

        if snapshot["state"] in {"running", "starting"} and snapshot["process_alive"]:
            step["status"] = "running"
            status["current_experiment_pid"] = snapshot.get("pid")
            _write_status(status_path, status)
            final_snapshot, exit_code = _watch_step(
                step, status, status_path, None, poll_interval, seed)
            if final_snapshot["state"] != "completed":
                final_state = (final_snapshot["state"]
                               if final_snapshot["state"] in {"failed", "interrupted"}
                               else "interrupted")
                return _set_campaign_failure(
                    status, status_path, step, final_state, exit_code,
                    "; ".join(final_snapshot.get("issues", [])
                              or ["Existing experiment did not complete successfully"]))
            try:
                experiment, summary_path, summary = _verify_completed_step(step, seed)
            except (OSError, ValueError, TypeError, csv.Error) as exc:
                return _set_campaign_failure(
                    status, status_path, step, "failed", 1,
                    f"Completed output integrity check failed: {exc}")
            step.update(
                status="completed", finished_at=utc_now(), exit_code=0,
                experiment_path=str(experiment), summary_path=str(summary_path),
                summary=summary)
            status.update(current_experiment_pid=None, error_details=None)
            _write_status(status_path, status)
            continue
        if snapshot["state"] == "starting":
            return _set_campaign_failure(
                status, status_path, step, "interrupted", 1,
                "Campaign runner status is still starting but no matching process "
                "is alive; retry resume after the monitor grace period.")

        resume_experiment = None
        if snapshot["state"] in {"failed", "interrupted"}:
            legacy_adoption = bool(
                legacy_validation and legacy_experiment
                and step["algorithm"] == "nsga2")
            if not resume and not legacy_adoption:
                return _set_campaign_failure(
                    status, status_path, step, snapshot["state"],
                    snapshot.get("exit_code"),
                    "; ".join(snapshot.get("issues", [])
                              or ["Explicit campaign resume is required"]))
            try:
                resume_experiment = _prepare_resume(step, snapshot)
            except (OSError, ValueError, RuntimeError) as exc:
                return _set_campaign_failure(
                    status, status_path, step, "failed", 1,
                    f"Campaign recovery validation failed: {exc}")
        elif snapshot["state"] == "inconsistent":
            return _set_campaign_failure(
                status, status_path, step, "interrupted", 1,
                "; ".join(snapshot.get("issues", [])
                          or ["Experiment state is inconsistent"]))
        elif snapshot["state"] == "unknown":
            output = Path(step["output_directory"])
            if output.exists() and any(output.iterdir()):
                return _set_campaign_failure(
                    status, status_path, step, "interrupted", 1,
                    "Campaign step has output but no valid experiment status; "
                    "manual recovery is required.")
        result = _run_step(
            step, status, status_path, seed, python_exe,
            registry_path, poll_interval, resume_experiment,
            recovery_source_compatibility=(
                recovery_source_compatibility
                if step["algorithm"] == "evolution"
                and resume_experiment is not None else None))
        if result is not None:
            return result

    status.update(
        status="completed",
        current_algorithm=None,
        current_experiment_pid=None,
        finished_at=utc_now(),
        exit_code=0,
        error_details=None,
    )
    _write_status(status_path, status)
    print(json.dumps(status, sort_keys=True))
    return 0


def run_campaign(evolution_config, nsga2_config, output_dir, seed, python_exe=None,
                 *, resume=False, registry_path=DEFAULT_REGISTRY_PATH,
                 poll_interval=15, stdout_log=None, stderr_log=None,
                 campaign_config=None, legacy_nsga2_experiment=None,
                 legacy_recovery_checkpoint=None,
                 recovery_source_compatibility=None):
    if poll_interval < 1:
        raise ValueError("Campaign monitor interval must be positive")
    if (recovery_source_compatibility is not None
            and recovery_source_compatibility
            not in RECOVERY_SOURCE_COMPATIBILITY_POLICIES):
        raise ValueError(
            "Unknown recovery source compatibility policy: "
            f"{recovery_source_compatibility!r}")
    output_dir = Path(output_dir).resolve()
    campaign_plan = load_campaign_plan(campaign_config) if campaign_config else None
    if campaign_plan:
        if seed != campaign_plan["seed"]:
            raise ValueError(
                f"Requested seed {seed} does not match campaign seed "
                f"{campaign_plan['seed']}")
        planned_nsga2 = campaign_plan["configs"]["nsga2"]
        planned_evolution = campaign_plan["configs"]["evolution"]
        if nsga2_config and Path(nsga2_config).resolve() != planned_nsga2:
            raise ValueError("NSGA-II config differs from the campaign plan")
        if evolution_config and Path(evolution_config).resolve() != planned_evolution:
            raise ValueError("Evolution config differs from the campaign plan")
        nsga2_config = planned_nsga2
        evolution_config = planned_evolution
    if evolution_config is None or nsga2_config is None:
        raise ValueError(
            "Both algorithm configs or a campaign config are required")
    if bool(legacy_nsga2_experiment) != bool(legacy_recovery_checkpoint):
        raise ValueError(
            "Legacy adoption requires both the experiment and recovery checkpoint paths")
    if legacy_nsga2_experiment:
        legacy_nsga2_experiment = Path(legacy_nsga2_experiment).resolve()
        legacy_recovery_checkpoint = Path(legacy_recovery_checkpoint).resolve()
        if legacy_nsga2_experiment.parent.parent.resolve() != output_dir:
            raise ValueError(
                "Legacy campaign output must be the existing NSGA-II output root")
        if not output_dir.is_dir():
            raise FileNotFoundError(
                "Legacy adoption cannot create a new NSGA-II output directory")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / "campaign.lock"
    try:
        with file_lock(lock_path, blocking=False):
            return _run_campaign_locked(
                evolution_config, nsga2_config, output_dir, seed,
                python_exe or sys.executable, registry_path, resume,
                poll_interval, stdout_log, stderr_log, campaign_plan,
                legacy_nsga2_experiment, legacy_recovery_checkpoint,
                recovery_source_compatibility)
    except MonitorAlreadyRunning:
        status_path = output_dir / "campaign_status.json"
        existing = read_json(status_path) if status_path.is_file() else {}
        print(json.dumps({
            "campaign_id": output_dir.name,
            "status": existing.get("status", "running"),
            "already_running": True,
            "output_directory": str(output_dir),
        }, sort_keys=True))
        return 0
    except Exception:
        status_path = output_dir / "campaign_status.json"
        status = read_json(status_path) if status_path.is_file() else None
        if status is not None and status.get("status") == "planned":
            status.update(
                status="failed",
                finished_at=utc_now(),
                exit_code=1,
                error_details=traceback.format_exc(),
            )
            _write_status(status_path, status)
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evolution-config")
    parser.add_argument("--nsga2-config")
    parser.add_argument("--campaign-config")
    parser.add_argument("--legacy-nsga2-experiment")
    parser.add_argument("--legacy-recovery-checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--recovery-source-compatibility",
        choices=tuple(RECOVERY_SOURCE_COMPATIBILITY_POLICIES),
        help="Explicit narrowly-scoped source compatibility for Evolution recovery")
    parser.add_argument("--poll-interval", type=int, default=15)
    parser.add_argument("--stdout-log")
    parser.add_argument("--stderr-log")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    evolution_config = Path(args.evolution_config) if args.evolution_config else None
    nsga2_config = Path(args.nsga2_config) if args.nsga2_config else None
    output_dir = Path(args.output_dir)
    registry_path = Path(args.registry)
    campaign_config = Path(args.campaign_config) if args.campaign_config else None
    legacy_experiment = (
        Path(args.legacy_nsga2_experiment)
        if args.legacy_nsga2_experiment else None)
    legacy_recovery = (
        Path(args.legacy_recovery_checkpoint)
        if args.legacy_recovery_checkpoint else None)
    if campaign_config is not None and not campaign_config.is_absolute():
        campaign_config = PROJECT_ROOT / campaign_config
    if legacy_experiment is not None and not legacy_experiment.is_absolute():
        legacy_experiment = PROJECT_ROOT / legacy_experiment
    if legacy_recovery is not None and not legacy_recovery.is_absolute():
        legacy_recovery = PROJECT_ROOT / legacy_recovery
    if evolution_config is not None and not evolution_config.is_absolute():
        evolution_config = PROJECT_ROOT / evolution_config
    if nsga2_config is not None and not nsga2_config.is_absolute():
        nsga2_config = PROJECT_ROOT / nsga2_config
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if not registry_path.is_absolute():
        registry_path = PROJECT_ROOT / registry_path
    return run_campaign(
        evolution_config, nsga2_config, output_dir, args.seed,
        args.python_exe, resume=args.resume, registry_path=registry_path,
        poll_interval=args.poll_interval, stdout_log=args.stdout_log,
        stderr_log=args.stderr_log, campaign_config=campaign_config,
        legacy_nsga2_experiment=legacy_experiment,
        legacy_recovery_checkpoint=legacy_recovery,
        recovery_source_compatibility=args.recovery_source_compatibility)


if __name__ == "__main__":
    raise SystemExit(main())
