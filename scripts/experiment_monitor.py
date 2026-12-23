"""Inspect registered experiments and write local monitoring records."""

import argparse
from datetime import datetime, timezone
import json

from experiment_monitoring import (
    DEFAULT_MONITOR_DIRECTORY,
    DEFAULT_REGISTRY_PATH,
    local_history,
    monitor_registry,
    registered_experiment_status,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--history", action="store_true")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument(
        "--monitor-directory", default=str(DEFAULT_MONITOR_DIRECTORY))
    parser.add_argument("--output-dir")
    parser.add_argument("--limit", type=int, default=20)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.status:
        report = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "experiments": registered_experiment_status(
                args.registry, args.output_dir),
        }
    elif args.history:
        report = local_history(
            args.registry, args.monitor_directory, args.limit)
    elif args.output_dir:
        raise SystemExit("--output-dir is only valid with --status")
    else:
        report = monitor_registry(args.registry, args.monitor_directory)
    print(json.dumps(
        report, sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
