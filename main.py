"""Run a configured architecture search."""

import argparse
import json
import sys
from pathlib import Path

from nas.config import load_config
from nas.experiment import run_search
from nas.finalize import finalize
from nas.comparison import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML search configuration")
    parser.add_argument("--results", type=Path, help="Override configured results directory")
    parser.add_argument("--study", type=Path, help="Add an experiment to an existing study")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted experiment")
    parser.add_argument("--restart", type=Path, help="Restart an experiment in a new study")
    parser.add_argument("--finalize", type=Path, help="Completed run directory to retrain and test")
    parser.add_argument("--epochs", type=int, help="Full finalist training budget")
    parser.add_argument("--compare", type=Path, nargs="+", help="Completed experiment directories")
    parser.add_argument("--report", type=Path, help="JSON comparison output")
    args = parser.parse_args()
    if args.compare:
        if args.config or args.finalize or args.study or args.resume or args.restart or args.epochs is not None or not args.report:
            parser.error("--compare requires --report and cannot be combined with search/finalize")
        report = compare(args.compare)
        with args.report.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
        print(f"Comparison: {args.report}")
        return
    if args.report:
        parser.error("--report requires --compare")
    if args.finalize:
        if args.config or args.study or args.resume or args.restart or args.epochs is None:
            parser.error("--finalize requires --epochs and cannot be combined with --config")
        print(f"Finalist: {finalize(args.finalize, args.epochs)}")
        return
    if ((not args.config and not args.resume and not args.restart) or args.epochs is not None
            or (args.study and (args.resume or args.restart))
            or (args.restart and (args.config or args.resume))):
        parser.error("Search requires --config, --resume or --restart; incompatible modes cannot be combined")
    config_path = args.config if args.config else (args.resume or args.restart) / "config.yaml"
    config = load_config(config_path)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    if args.restart:
        config.setdefault("checkpoint", {}).update(mode="restart", experiment_path=str(args.restart))
    results_root = (args.resume.resolve().parent.parent if args.resume else
                    (args.results or args.restart.resolve().parent.parent) if args.restart else
                    args.results or Path(config.get("experiment", {}).get("output_dir", "results")))
    try:
        print(f"Experiment: {run_search(config, results_root, args.study, resume_path=args.resume)}")
    except KeyboardInterrupt:
        print("Search interrupted. Resume from its latest saved checkpoint if available.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
