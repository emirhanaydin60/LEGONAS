"""Evaluate Tiny-ImageNet runs that stopped at the old test/train-val duplicate guard.

2026-12-01: runs started before the guard became a recorded count train normally and
then fail before reading any test batch. This script waits for each given run directory
to reach that failed state (it polls the run's own status.json)
and then calls evaluate_test_only.py on CPU, once per run. Runs that finish normally
(test_metrics.json written) are skipped.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_test_only  # noqa: E402


def state(output):
    if (output / "test_metrics.json").exists():
        return "done"
    try:
        status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "waiting"
    if status.get("state") == "failed" and evaluate_test_only.OVERLAP in (status.get("error") or ""):
        return "evaluate"
    if status.get("state") == "failed":
        return "other_failure"
    return "waiting"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--max-hours", type=float, default=10)
    args = parser.parse_args(argv)
    deadline = time.time() + args.max_hours * 3600
    pending = [p.resolve() for p in args.outputs]
    while pending and time.time() < deadline:
        for output in list(pending):
            current = state(output)
            if current == "waiting":
                continue
            pending.remove(output)
            if current == "evaluate":
                print(f"{time.strftime('%H:%M')} evaluating {output.name}", flush=True)
                evaluate_test_only.main([str(output), "--device", "cpu", "--threads", "2"])
            else:
                print(f"{time.strftime('%H:%M')} skip {output.name}: {current}", flush=True)
        if pending:
            time.sleep(args.poll_seconds)
    for output in pending:
        print(f"timeout waiting for {output.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
