"""Short, non-training worker used to verify Windows process isolation."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import psutil


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, data):
    descriptor, temporary = tempfile.mkstemp(
        prefix=".status-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--resume-experiment")
    parser.add_argument("--registry")
    parser.add_argument("--stdout-log", required=True)
    parser.add_argument("--stderr-log", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "experiment_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    started = utc_now()
    status.update(
        algorithm=args.algorithm,
        seed=args.seed,
        configuration_path=str(Path(args.config).resolve()),
        python_pid=os.getpid(),
        process_start_time=datetime.fromtimestamp(
            psutil.Process().create_time(), timezone.utc).isoformat(),
        status="running",
        started_at=started,
        last_status_update=started,
        log_files={"stdout": args.stdout_log, "stderr": args.stderr_log},
    )
    atomic_write(status_path, status)
    print("synthetic independent worker started", flush=True)
    print("synthetic worker stderr redirect verified", file=sys.stderr, flush=True)
    time.sleep(3)
    finished = utc_now()
    status.update(status="completed", finished_at=finished,
                  last_status_update=finished, exit_code=0,
                  proposal_count=0, completed_run_count=0, failed_run_count=0)
    atomic_write(status_path, status)
    print("synthetic independent worker completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
