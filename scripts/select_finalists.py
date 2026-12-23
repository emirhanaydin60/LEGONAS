"""Select validation-only v1.1 finalists using the pre-registered rules."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
GENES = ("stem", "stage1", "stage2", "stage3", "stage4")
RULES = (
    "R1: best macro_f1 overall",
    "R2: best macro_f1 with parameters <= 100000",
    "R3: best macro_f1 with parameters <= 200000",
    "R4: best macro_f1 with parameters <= 300000",
    "R5: lowest flops with macro_f1 >= 0.85",
)
TIE_BREAK = (
    "R1–R4: sort key (-macro_f1, parameters, flops, run_id); "
    "R5: sort key (flops, -macro_f1, parameters, run_id)"
)


def _genome(record):
    return tuple(str(record[key]) for key in GENES)


def _display_path(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _run_directories(experiments_root):
    matches = {}
    for current, directories, _ in os.walk(experiments_root):
        directories.sort()
        prune = []
        for name in directories:
            if name.startswith("run_"):
                run_dir = Path(current) / name
                if (run_dir / "run.json").is_file():
                    matches.setdefault(name, []).append(run_dir)
                prune.append(name)
        for name in prune:
            directories.remove(name)
    return matches


def _validate_run(row, directories):
    run_id = row["run_id"]
    matches = directories.get(run_id, [])
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one run directory for {run_id}, found {len(matches)}")
    run_dir = matches[0]
    with (run_dir / "run.json").open(encoding="utf-8") as file:
        run = json.load(file)
    if _genome(run.get("genome", {})) != _genome(row):
        raise ValueError(f"Genome mismatch between CSV and {run_dir / 'run.json'}")
    return run_dir


def _sort_candidates(rows, rule_index):
    if rule_index == 4:
        selected = [row for row in rows if float(row["macro_f1"]) >= 0.85]
        selected.sort(key=lambda row: (
            float(row["flops"]), -float(row["macro_f1"]), int(row["parameters"]), row["run_id"]))
        return selected
    bounds = (None, 100000, 200000, 300000)
    bound = bounds[rule_index]
    selected = [row for row in rows if bound is None or int(row["parameters"]) <= bound]
    selected.sort(key=lambda row: (
        -float(row["macro_f1"]), int(row["parameters"]), float(row["flops"]), row["run_id"]))
    return selected


def select(candidates_path, experiments_root):
    source_bytes = candidates_path.read_bytes()
    with candidates_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required = set(("algorithm", *GENES, "macro_f1", "parameters", "flops", "run_id"))
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Candidate CSV is empty or missing columns: {sorted(required)}")
    directories = _run_directories(experiments_root)
    for row in rows:
        row["_run_dir"] = _validate_run(row, directories)

    chosen = []
    chosen_genomes = set()
    no_candidate_rules = []
    for index, rule_text in enumerate(RULES):
        ranked = _sort_candidates(rows, index)
        skipped = []
        result = None
        for rank, row in enumerate(ranked, 1):
            genome = _genome(row)
            if genome in chosen_genomes:
                skipped.append(row["run_id"])
                continue
            result = {
                "rule": f"R{index + 1}",
                "rule_text": rule_text,
                "rank_within_rule": rank,
                "algorithm": row["algorithm"],
                **{gene: row[gene] for gene in GENES},
                "macro_f1": float(row["macro_f1"]),
                "parameters": int(row["parameters"]),
                "flops": float(row["flops"]),
                "run_id": row["run_id"],
                "run_dir": _display_path(row["_run_dir"]),
                "skipped_already_chosen": skipped,
            }
            chosen_genomes.add(genome)
            chosen.append(result)
            break
        if result is None:
            no_candidate_rules.append(f"R{index + 1}")
    return {
        "selection_version": "v11-1",
        "source_csv": _display_path(candidates_path),
        "source_csv_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "experiments_root": _display_path(experiments_root),
        "rules": list(RULES),
        "tie_break": TIE_BREAK,
        "chosen": chosen,
        "no_candidate_rules": no_candidate_rules,
    }


def _print_table(result):
    columns = ("Rule", "Rank", "Algorithm", "stem/stage1-4", "macro_f1",
               "parameters", "flops", "run_id", "run_dir")
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    chosen = {item["rule"]: item for item in result["chosen"]}
    for index in range(1, len(RULES) + 1):
        rule = f"R{index}"
        item = chosen.get(rule)
        if item is None:
            print(f"| {rule} | - | no_candidate | - | - | - | - | - | - |")
            continue
        genome = "/".join(item[key] for key in GENES)
        print("| {} | {} | {} | {} | {:.6f} | {} | {} | {} | {} |".format(
            rule, item["rank_within_rule"], item["algorithm"], genome,
            item["macro_f1"], item["parameters"], item["flops"], item["run_id"], item["run_dir"]))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Deterministically select five validation-only finalists; never writes under experiments/.")
    parser.add_argument("--candidates", type=Path,
                        default=ROOT / "docs" / "reports" / "v1_cifar10_seed11" / "candidates_unique.csv",
                        help="Candidate CSV (default: docs/reports/v1_cifar10_seed11/candidates_unique.csv)")
    parser.add_argument("--experiments-root", type=Path,
                        default=ROOT / "experiments" / "cifar10_nas_fullscale_nsga2_seed11",
                        help="Read-only root containing search run directories")
    parser.add_argument("--output", type=Path, default=ROOT / "configs" / "v11" / "finalists.json",
                        help="Output JSON path (default: configs/v11/finalists.json)")
    parser.add_argument("--dry-run", action="store_true", help="Print selections without writing JSON")
    args = parser.parse_args(argv)
    candidates_path = args.candidates if args.candidates.is_absolute() else ROOT / args.candidates
    experiments_root = args.experiments_root if args.experiments_root.is_absolute() else ROOT / args.experiments_root
    candidates_path = candidates_path.resolve()
    experiments_root = experiments_root.resolve()
    result = select(candidates_path, experiments_root)
    _print_table(result)
    if not args.dry_run:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
