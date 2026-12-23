"""Run one resumable LEGONAS experiment as a standalone Python process."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import traceback

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nas.campaign import ResourceMonitor
from nas.config import load_config, resolve_config
from nas import experiment as experiment_module
from nas.experiment import run_search
from experiment_monitoring import DEFAULT_REGISTRY_PATH, register_experiment
from recovery_compatibility import (
    RECOVERY_SOURCE_COMPATIBILITY_POLICIES,
    apply_recovery_source_compatibility,
    validate_recovery_source_compatibility,
)


LOG = logging.getLogger("legonas.experiment_runner")
TERMINAL_STATUSES = {"completed", "failed", "interrupted"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def process_start_time(pid):
    return datetime.fromtimestamp(psutil.Process(pid).create_time(), timezone.utc).isoformat()


def atomic_write_json(path, value):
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


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def validate_request(config_path, algorithm, seed):
    config = resolve_config(load_config(config_path))
    configured_algorithm = config["search"]["algorithm"]
    if configured_algorithm != algorithm:
        raise ValueError(
            f"Requested algorithm {algorithm!r} does not match configuration "
            f"algorithm {configured_algorithm!r}")
    seeds = {
        "top-level": config["seed"],
        "search": config["search"]["seed"],
        "training": config["training"]["seed"],
    }
    if any(value != seed for value in seeds.values()):
        raise ValueError(
            f"Requested seed {seed} does not match configured seeds: {seeds}")
    return config


def _is_same_process(pid, start_time):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        process = psutil.Process(pid)
        if start_time:
            saved = datetime.fromisoformat(start_time).timestamp()
            return abs(process.create_time() - saved) < 2.0
        return process.is_running()
    except (psutil.Error, ValueError, TypeError):
        return False


def _experiment_path(output_dir, resume_experiment=None):
    if resume_experiment is not None:
        return Path(resume_experiment).resolve()
    candidates = [
        path.parent
        for path in output_dir.glob("study_*/experiment_*/experiment.json")
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def progress_snapshot(output_dir, experiment_path=None):
    output_dir = Path(output_dir)
    experiment_path = (Path(experiment_path) if experiment_path is not None
                       else _experiment_path(output_dir))
    progress = {
        "experiment_path": str(experiment_path) if experiment_path is not None else None,
        "experiment_id": experiment_path.name if experiment_path is not None else None,
        "current_iteration": 0,
        "proposal_count": 0,
        "unique_architecture_count": 0,
        "cache_hit_count": 0,
        "completed_run_count": 0,
        "failed_run_count": 0,
        "search_journal_path": None,
    }
    if experiment_path is None:
        return progress

    journal_path = experiment_path / "search_checkpoint.json"
    if journal_path.is_file():
        journal = read_json(journal_path)
        records = journal.get("records", [])
        progress.update(
            search_journal_path=str(journal_path),
            current_iteration=int(journal.get("completed_iterations", 0)),
            proposal_count=len(records),
            unique_architecture_count=len({
                record.get("architecture_id") for record in records
                if record.get("architecture_id")
            }),
            cache_hit_count=sum(bool(record.get("cache_hit")) for record in records),
        )

    statuses = []
    for run_file in experiment_path.glob("run_*/run.json"):
        statuses.append(read_json(run_file).get("status"))
    progress["completed_run_count"] = statuses.count("completed")
    progress["failed_run_count"] = statuses.count("failed")
    return progress


def _safe_progress_snapshot(output_dir, experiment_path):
    try:
        return progress_snapshot(output_dir, experiment_path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        LOG.error("Unable to read authoritative search progress: %s", exc)
        return {"progress_error": f"{type(exc).__name__}: {exc}"}


class StatusStore:
    def __init__(self, path, initial):
        self.path = Path(path)
        self.data = dict(initial)
        self.lock = threading.RLock()
        self.write()

    def update(self, **fields):
        with self.lock:
            self.data.update(fields)
            self.data["last_status_update"] = utc_now()
            self.write()

    def write(self):
        with self.lock:
            atomic_write_json(self.path, self.data)


def _setup_logging(log_directory):
    log_directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(log_directory / "runner.log", encoding="utf-8"),
        ],
        force=True,
    )


def _validate_output(output_dir, status_path, resume_experiment):
    if resume_experiment is not None:
        experiment = Path(resume_experiment).resolve()
        try:
            experiment.relative_to(output_dir)
        except ValueError as exc:
            raise ValueError("Resume experiment must be inside output-dir") from exc
        if not (experiment / "experiment.json").is_file():
            raise ValueError("Resume path is not a recorded experiment")
        return

    allowed = {"logs", "experiment_status.json"}
    unexpected = [
        path for path in output_dir.iterdir()
        if path.name not in allowed
        and not re.fullmatch(
            r"\.experiment_status_[0-9a-f]{32}\.(?:tmp|bak)", path.name)
        and not re.fullmatch(
            r"\.experiment_status\.json\.[A-Za-z0-9_-]+\.tmp", path.name)
    ]
    if unexpected:
        raise FileExistsError(f"Output directory is not isolated: {output_dir}")
    if any(output_dir.glob("study_*/experiment_*/experiment.json")):
        raise FileExistsError(
            "Output directory already contains an experiment; specify "
            "--resume-experiment to continue it")
    if status_path.is_file():
        previous = read_json(status_path)
        started_here = (
            previous.get("status") == "starting"
            and previous.get("python_pid") == os.getpid())
        if previous.get("status") != "planned" and not started_here:
            raise FileExistsError(
                f"Output directory already has experiment status {previous.get('status')!r}")


def _write_runner_summary(output_dir, status, search_summary=None):
    atomic_write_json(
        Path(output_dir) / "runner_summary.json",
        {
            "experiment_id": status.get("experiment_id"),
            "algorithm": status.get("algorithm"),
            "seed": status.get("seed"),
            "status": status.get("status"),
            "started_at": status.get("started_at"),
            "finished_at": status.get("finished_at"),
            "exit_code": status.get("exit_code"),
            "experiment_path": status.get("experiment_path"),
            "error_details": status.get("error_details"),
            "search_summary": search_summary,
            "recovery_source_compatibility": status.get(
                "recovery_source_compatibility"),
        },
    )


def run_experiment(config_path, output_dir, algorithm, seed, *,
                   resume_experiment=None, progress_interval=15,
                   stdout_log=None, stderr_log=None, registry_path=None,
                   recovery_source_compatibility=None, search_strategy="nsga2"):
    if search_strategy not in {"nsga2", "uniform_random"}:
        raise ValueError(f"Unknown search strategy {search_strategy!r}")
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()
    resume_experiment = (Path(resume_experiment).resolve()
                         if resume_experiment is not None else None)
    if (recovery_source_compatibility is not None
            and resume_experiment is None):
        raise ValueError(
            "Recovery source compatibility can only be used with an explicit resume")
    if (recovery_source_compatibility is not None
            and algorithm not in {"evolution", "regularized_evolution"}):
        raise ValueError(
            "Recovery source compatibility is only approved for Evolution recovery")
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "experiment_status.json"
    previous = read_json(status_path) if status_path.is_file() else {}
    resume_origin = (previous.get("resume_from_status") or previous.get("status"))
    if resume_experiment is not None:
        recorded_experiment = read_json(resume_experiment / "experiment.json")
        recorded_status = recorded_experiment.get("status")
        if recorded_status == "completed":
            raise ValueError("A completed experiment cannot be resumed")
        if (previous.get("status") in {"starting", "running"}
                and _is_same_process(previous.get("python_pid"),
                                    previous.get("process_start_time"))):
            raise RuntimeError(
                f"Experiment runner PID {previous['python_pid']} is still active")
        if (previous.get("status") in {"starting", "running"}
                and resume_origin not in {"failed", "interrupted"}):
            raise RuntimeError(
                "Experiment status is still active; use the local monitor to confirm "
                "it is interrupted before resuming")
        if (recorded_status == "running"
                and resume_origin not in {"failed", "interrupted"}):
            raise RuntimeError(
                "Experiment journal says running but no confirmed interrupted/failed "
                "runner status exists; refusing a duplicate resume")
        strategy_path = resume_experiment / "search_strategy.json"
        recorded_strategy = (
            read_json(strategy_path).get("strategy", "nsga2")
            if strategy_path.is_file() else "nsga2")
        if recorded_strategy != search_strategy:
            raise ValueError(
                f"Cannot resume with search strategy {search_strategy!r}; "
                f"experiment uses {recorded_strategy!r}")
    compatibility_report = None
    if recovery_source_compatibility is not None:
        compatibility_report = validate_recovery_source_compatibility(
            resume_experiment, recovery_source_compatibility)
    if _is_same_process(previous.get("python_pid"),
                        previous.get("process_start_time")):
        raise RuntimeError(
            f"Experiment runner PID {previous['python_pid']} is already running")
    if (resume_experiment is None and previous
            and previous.get("status") != "planned"):
        raise FileExistsError(
            "Existing status is not a planned launch; use --resume-experiment "
            "or a new output directory")

    started_at = utc_now()
    process_started = process_start_time(os.getpid())
    log_files = {
        "stdout": str(Path(stdout_log).resolve()) if stdout_log else str(logs / "runner.stdout.log"),
        "stderr": str(Path(stderr_log).resolve()) if stderr_log else str(logs / "runner.stderr.log"),
        "runner": str(logs / "runner.log"),
    }
    status = {
        "experiment_id": previous.get("experiment_id") or output_dir.name,
        "algorithm": algorithm,
        "seed": seed,
        "configuration_path": str(config_path),
        "python_pid": os.getpid(),
        "process_start_time": process_started,
        "status": "starting",
        "created_at": previous.get("created_at", started_at),
        "started_at": started_at,
        "last_status_update": started_at,
        "current_iteration": 0,
        "proposal_count": 0,
        "unique_architecture_count": 0,
        "cache_hit_count": 0,
        "completed_run_count": 0,
        "failed_run_count": 0,
        "experiment_path": str(resume_experiment) if resume_experiment else None,
        "output_directory": str(output_dir),
        "log_files": log_files,
        "exit_code": None,
        "error_details": None,
    }
    # Keep default NSGA-II launches unchanged: no strategy file or status key is emitted.
    if search_strategy == "uniform_random":
        status["search_strategy"] = search_strategy
    if resume_experiment is not None:
        status["resume_from_status"] = resume_origin
    if compatibility_report is not None:
        status["recovery_source_compatibility"] = compatibility_report
    store = StatusStore(status_path, status)

    stop_progress = threading.Event()
    watcher = None

    def watch_progress():
        while not stop_progress.wait(progress_interval):
            store.update(**_safe_progress_snapshot(
                output_dir, store.data.get("experiment_path")))

    try:
        _setup_logging(logs)
        if registry_path is not None:
            register_experiment(registry_path, status)
        _validate_output(output_dir, status_path, resume_experiment)
        config = validate_request(config_path, algorithm, seed)
        if search_strategy == "uniform_random" and config["search"]["algorithm"] != "nsga2":
            raise ValueError(
                "The uniform_random search strategy is only supported with the "
                "nsga2 algorithm")
        store.update(status="running")
        watcher = threading.Thread(
            target=watch_progress, name="legonas-status-watcher", daemon=True)
        watcher.start()
        LOG.info("Starting %s experiment seed=%d in %s",
                 algorithm, seed, output_dir)
        compatibility_context = (
            apply_recovery_source_compatibility(compatibility_report)
            if compatibility_report is not None else nullcontext())
        strategy_context = nullcontext()
        strategy_record = None
        if search_strategy == "uniform_random":
            from random_search_strategy import STRATEGY_NAME, installed, module_sha256

            strategy_record = {
                "strategy": STRATEGY_NAME,
                "module": "scripts/random_search_strategy.py",
                "sha256": module_sha256(),
            }

            def record_strategy_before_search(path, value):
                path = Path(path)
                if path.name == "experiment.json":
                    strategy_path = path.parent / "search_strategy.json"
                    if not strategy_path.exists():
                        atomic_write_json(strategy_path, strategy_record)
                    store.update(experiment_path=str(path.parent.resolve()))
                original_write_json(path, value)

            original_write_json = experiment_module.write_json
            experiment_module.write_json = record_strategy_before_search
            strategy_context = installed()
        try:
            with strategy_context:
                with compatibility_context:
                    with ResourceMonitor(output_dir):
                        experiment_path = run_search(
                            config, output_dir, resume_path=resume_experiment)
        finally:
            if strategy_record is not None:
                experiment_module.write_json = original_write_json
        if strategy_record is not None:
            strategy_path = experiment_path / "search_strategy.json"
            if not strategy_path.exists():
                atomic_write_json(strategy_path, strategy_record)
        search_summary = read_json(experiment_path / "summary.json")
        progress = progress_snapshot(output_dir, experiment_path)
        finished_at = utc_now()
        store.update(
            **progress,
            status="completed",
            finished_at=finished_at,
            exit_code=0,
            error_details=None,
        )
        _write_runner_summary(output_dir, store.data, search_summary)
        LOG.info("Experiment completed: %s", experiment_path)
        print(json.dumps({
            "experiment_path": str(experiment_path),
            "status": "completed",
            "summary": search_summary,
        }, sort_keys=True))
        return 0
    except KeyboardInterrupt:
        finished_at = utc_now()
        progress = _safe_progress_snapshot(
            output_dir, store.data.get("experiment_path"))
        store.update(
            **progress,
            status="interrupted",
            finished_at=finished_at,
            exit_code=130,
            error_details="KeyboardInterrupt",
        )
        _write_runner_summary(output_dir, store.data)
        LOG.warning("Experiment interrupted; existing checkpoints are preserved")
        return 130
    except Exception:
        error_details = traceback.format_exc()
        finished_at = utc_now()
        progress = _safe_progress_snapshot(
            output_dir, store.data.get("experiment_path"))
        store.update(
            **progress,
            status="failed",
            finished_at=finished_at,
            exit_code=1,
            error_details=error_details,
        )
        _write_runner_summary(output_dir, store.data)
        LOG.error("Experiment failed:\n%s", error_details)
        return 1
    finally:
        stop_progress.set()
        if watcher is not None:
            watcher.join()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--algorithm", required=True,
        choices=("evolution", "regularized_evolution", "nsga2"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--resume-experiment")
    parser.add_argument(
        "--search-strategy", choices=("nsga2", "uniform_random"), default="nsga2")
    parser.add_argument(
        "--recovery-source-compatibility",
        choices=tuple(RECOVERY_SOURCE_COMPATIBILITY_POLICIES),
        help="Explicit narrowly-scoped source compatibility for a resume")
    parser.add_argument("--stdout-log")
    parser.add_argument("--stderr-log")
    parser.add_argument(
        "--registry", default=str(DEFAULT_REGISTRY_PATH),
        help="Local experiment registry used by the scheduled monitor")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    resume = Path(args.resume_experiment) if args.resume_experiment else None
    if resume is not None and not resume.is_absolute():
        resume = PROJECT_ROOT / resume
    stdout_log = Path(args.stdout_log) if args.stdout_log else None
    if stdout_log is not None and not stdout_log.is_absolute():
        stdout_log = output_dir / stdout_log
    stderr_log = Path(args.stderr_log) if args.stderr_log else None
    if stderr_log is not None and not stderr_log.is_absolute():
        stderr_log = output_dir / stderr_log
    return run_experiment(
        config_path, output_dir, args.algorithm, args.seed,
        resume_experiment=resume, stdout_log=stdout_log, stderr_log=stderr_log,
        registry_path=args.registry,
        recovery_source_compatibility=args.recovery_source_compatibility,
        search_strategy=args.search_strategy)


if __name__ == "__main__":
    raise SystemExit(main())
