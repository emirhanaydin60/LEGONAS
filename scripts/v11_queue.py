"""Run the LEGONAS v1.1 experiment queue sequentially and restart-safely.

Each step is executed as a child process. Completed steps are skipped, so the
queue can be stopped and started again at any time; searches are resumed with
``--resume-experiment``, campaigns with ``--resume`` and ``train_fixed`` runs
resume from their own recovery files. Progress is written atomically to
``<output_root>/status.json`` (orchestra status format); the queue never reads
or writes the v1 experiment folders.

Usage (repository root):
    python -I scripts/v11_queue.py --queue configs/v11/queue.yaml [--wait-pid PID]
        [--phases A B] [--dry-run]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader may hold the file briefly.
            time.sleep(0.25 * (attempt + 1))
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def model_slug(model):
    return model.replace("torchvision:", "tv_").replace("genome:", "g_").replace(",", "-").replace(":", "_")


def finalist_models(path):
    data = read_json(REPO / path)
    if not data:
        raise FileNotFoundError(f"Finalists file missing or invalid: {path} (run scripts/select_finalists.py)")
    if isinstance(data, list):
        items = data
    else:
        items = data.get("chosen") or data.get("finalists") or data.get("selected") or []
    models = []
    for item in items:
        genome = [item[g] for g in ("stem", "stage1", "stage2", "stage3", "stage4")]
        models.append("genome:" + ",".join(genome))
    if not models:
        raise ValueError(f"No finalists in {path}")
    return models


def expand(queue, phases):
    """Turn queue.yaml into a flat list of concrete jobs."""
    root = REPO / queue.get("output_root", "experiments/v11")
    defaults = queue.get("defaults", {})
    python = sys.executable
    jobs = []
    for phase_name, phase in queue["phases"].items():
        if phases and phase_name not in phases:
            continue
        if not phase.get("enabled", True):
            continue
        for step in phase["steps"]:
            if not step.get("enabled", True):
                continue
            kind = step["kind"]
            if kind == "script":
                jobs.append({"id": step["id"], "phase": phase_name, "kind": kind,
                             "required": bool(step.get("required", False)),
                             "cmd": [python, *[str(a) for a in step["args"]]],
                             "done": lambda s=step: (REPO / s["done_file"]).is_file()})
            elif kind == "train_fixed":
                models = (finalist_models(step["models_from"]) if "models_from" in step
                          else step["models"])
                for model in models:
                    for seed in step["seeds"]:
                        out = root / step["output"] / f"{model_slug(model)}_s{seed}"
                        cmd = [python, "scripts/train_fixed.py",
                               "--base-config", step.get("base_config", defaults["base_config"]),
                               "--protocol-config", step["protocol_config"],
                               "--model", model, "--seed", str(seed), "--output", str(out),
                               "--device", step.get("device", defaults.get("device", "cuda"))]
                        if step.get("evaluate_test"):
                            cmd.append("--evaluate-test")
                        jobs.append({"id": f"{step['id']}/{out.name}", "phase": phase_name,
                                     "kind": kind, "cmd": cmd, "output": out,
                                     "done": lambda o=out: (read_json(o / "status.json") or {}).get("state") == "completed"})
            elif kind == "search":
                out = root / step["output"]
                jobs.append({"id": step["id"], "phase": phase_name, "kind": kind, "output": out,
                             "step": step, "python": python,
                             "done": lambda o=out: (read_json(o / "experiment_status.json") or {}).get("status") == "completed"})
            elif kind == "campaign":
                out = root / step["output"]
                jobs.append({"id": step["id"], "phase": phase_name, "kind": kind, "output": out,
                             "step": step, "python": python,
                             "done": lambda o=out: (read_json(o / "campaign_status.json") or {}).get("status") == "completed"})
            else:
                raise ValueError(f"Unknown step kind: {kind}")
    return jobs


def search_command(job):
    step, out = job["step"], job["output"]
    cmd = [job["python"], "scripts/experiment_runner.py", "--config", step["config"],
           "--output-dir", str(out), "--algorithm", step["algorithm"], "--seed", str(step["seed"])]
    if step.get("search_strategy"):
        cmd += ["--search-strategy", step["search_strategy"]]
    status = read_json(out / "experiment_status.json") or {}
    if status.get("experiment_path") and (Path(status["experiment_path"]) / "experiment.json").is_file():
        cmd += ["--resume-experiment", status["experiment_path"]]
    return cmd


def campaign_command(job):
    step, out = job["step"], job["output"]
    cmd = [job["python"], "scripts/experiment_campaign_runner.py",
           "--campaign-config", step["plan"], "--output-dir", str(out), "--seed", str(step["seed"]),
           "--python-exe", job["python"]]
    if (out / "campaign_status.json").is_file():
        cmd.append("--resume")
    return cmd


def wait_for_pid(pid, status_path, status):
    """Block until another process (e.g. a running training) exits."""
    import ctypes
    synchronize = 0x00100000
    handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, int(pid)) if os.name == "nt" else None
    status.update(state="waiting", message=f"Waiting for PID {pid} to exit", updated_at=now())
    atomic_json(status_path, status)
    if os.name == "nt":
        if not handle:
            return
        ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        ctypes.windll.kernel32.CloseHandle(handle)
    else:
        while Path(f"/proc/{pid}").exists():
            time.sleep(30)


def gpu_utilization():
    """Return the maximum GPU utilization in percent, or None if nvidia-smi fails."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout
        return max(int(line.strip()) for line in output.splitlines() if line.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_for_gpu_idle(status_path, status, threshold=10, samples=3, interval=60,
                      probe=gpu_utilization, sleep=time.sleep):
    """Block until GPU utilization stays below threshold for `samples` checks in a row."""
    status.update(state="waiting", updated_at=now(),
                  message=f"Waiting until GPU utilization < {threshold}% for {samples} checks")
    atomic_json(status_path, status)
    quiet = 0
    while quiet < samples:
        value = probe()
        quiet = quiet + 1 if value is not None and value < threshold else 0
        if quiet < samples:
            sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queue", default="configs/v11/queue.yaml")
    parser.add_argument("--phases", nargs="*", help="Run only these phases (default: all enabled)")
    parser.add_argument("--wait-pid", type=int, help="Start only after this process exits")
    parser.add_argument("--wait-gpu-idle", action="store_true",
                        help="After --wait-pid, also wait until the GPU is idle (<10%% for 3 minutes)")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the jobs and their state only")
    args = parser.parse_args(argv)
    os.chdir(REPO)
    queue = yaml.safe_load((REPO / args.queue).read_text(encoding="utf-8"))
    root = REPO / queue.get("output_root", "experiments/v11")
    status_path = root / "status.json"
    lock = root / "queue.lock"
    jobs = expand(queue, args.phases)
    if args.dry_run:
        for job in jobs:
            print(f"[{'done' if job['done']() else 'todo'}] {job['phase']} {job['id']}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        print(f"Queue lock exists: {lock}. Another queue may be running; delete the lock only if not.")
        return 2
    status = {"run_name": "legonas-v11-queue", "state": "running", "started_at": now(),
              "updated_at": now(), "pid": os.getpid(),
              "progress": {"current": 0, "total": len(jobs), "unit": "steps"},
              "best": {}, "last": {}, "eta_minutes": None, "message": "",
              "steps": {job["id"]: "pending" for job in jobs}}
    failures = 0
    try:
        if args.wait_pid:
            wait_for_pid(args.wait_pid, status_path, status)
        if args.wait_gpu_idle:
            wait_for_gpu_idle(status_path, status)
        for index, job in enumerate(jobs, 1):
            status["progress"]["current"] = index - 1
            if job["done"]():
                status["steps"][job["id"]] = "completed"
                continue
            if job["kind"] == "search":
                cmd = search_command(job)
            elif job["kind"] == "campaign":
                cmd = campaign_command(job)
            else:
                cmd = job["cmd"]
            log_dir = root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log = log_dir / (job["id"].replace("/", "__") + ".log")
            status.update(state="running", message=f"Running {job['id']}", updated_at=now())
            status["steps"][job["id"]] = "running"
            status["last"] = {"step": job["id"], "started_at": now(), "command": cmd, "log": str(log)}
            atomic_json(status_path, status)
            with log.open("a", encoding="utf-8") as handle:
                handle.write(f"\n===== {now()} {' '.join(cmd)}\n")
                handle.flush()
                code = subprocess.call(cmd, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT)
            ok = code == 0 and job["done"]()
            status["steps"][job["id"]] = "completed" if ok else f"failed (exit {code})"
            status["last"].update(finished_at=now(), exit_code=code)
            status["updated_at"] = now()
            atomic_json(status_path, status)
            if not ok:
                failures += 1
                if args.stop_on_failure or job.get("required"):
                    break
        status["progress"]["current"] = sum(v == "completed" for v in status["steps"].values())
        status.update(state="failed" if failures else "finished", updated_at=now(),
                      message=f"{failures} step(s) failed; rerun the queue to retry" if failures else "All steps completed")
        atomic_json(status_path, status)
    except BaseException as exc:
        status.update(state="failed", updated_at=now(), message=f"Queue stopped: {exc!r}")
        atomic_json(status_path, status)
        raise
    finally:
        lock.unlink(missing_ok=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
