"""Zero-cost random-sampling baseline from the v1 search history (CIFAR-10, seed 11).

The first `initial_population` evaluations of each search (NSGA-II, then Evolution) are
uniform random samples of the search space (nas/optimization/common.py and evolution.py).
They are compared with the architectures the searches proposed afterwards, all trained
with the same search protocol (validation Macro-F1; the test set is not used).

Outputs (docs/reports/v1_random_baseline/): candidates.csv (origin per evaluation),
summary.json, README tables are written by hand from summary.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEARCHES = {
    "nsga2": "experiments/cifar10_nas_fullscale_nsga2_seed11/study_nsga2-fullscale-seed-11",
    "evolution": "experiments/cifar10_nas_fullscale_nsga2_seed11/evolution/study_evolution-fullscale-seed-11",
}
GENES = ("stem", "stage1", "stage2", "stage3", "stage4")


def load(search_dir, initial):
    checkpoint = next((ROOT / search_dir).glob("experiment_*/search_checkpoint.json"))
    records = json.loads(checkpoint.read_text(encoding="utf-8"))["records"]
    rows = []
    for index, record in enumerate(records):
        metrics = record["metrics"]
        rows.append({"order": index, "origin": "random" if index < initial else "search",
                     "architecture": ",".join(record["genome"][g] for g in GENES),
                     "macro_f1": float(metrics["macro_f1"]),
                     "parameters": int(metrics.get("inference_parameters") or metrics["parameters"]),
                     "flops": float(metrics["flops"])})
    return rows


def dominated(point, others):
    """point = (f1, params); dominated if another is >= in F1 and <= in params, one strictly."""
    f1, params = point
    return any(o[0] >= f1 and o[1] <= params and (o[0] > f1 or o[1] < params) for o in others)


def hypervolume(points, ref_params=1e7):
    """2-D hypervolume of (1 - F1, log10 params) w.r.t. (1, log10 ref_params)."""
    pts = sorted({(1 - f, np.log10(p)) for f, p in points if p < ref_params})
    front, best_y = [], np.inf
    for x, y in pts:
        if y < best_y:
            front.append((x, y))
            best_y = y
    area, ref_x, ref_y = 0.0, 1.0, np.log10(ref_params)
    for i, (x, y) in enumerate(front):
        next_x = front[i + 1][0] if i + 1 < len(front) else ref_x
        area += (next_x - x) * (ref_y - y)
    return area


def best_of_k(values, k, draws=20000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.mean(rng.choice(values, size=(draws, k), replace=True).max(axis=1)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/reports/v1_random_baseline")
    args = parser.parse_args(argv)
    rows = []
    for name, path in SEARCHES.items():
        for row in load(path, args.initial):
            rows.append({"algorithm": name, **row})
    # Unique architectures; a repeat keeps its first origin (random wins over search).
    unique = {}
    for row in rows:
        unique.setdefault(row["architecture"], row)
    random_rows = [r for r in unique.values() if r["origin"] == "random"]
    search_rows = [r for r in unique.values() if r["origin"] == "search"]
    rand_f1 = np.array([r["macro_f1"] for r in random_rows])
    search_f1 = np.array([r["macro_f1"] for r in search_rows])
    rand_pts = [(r["macro_f1"], r["parameters"]) for r in random_rows]
    search_pts = [(r["macro_f1"], r["parameters"]) for r in search_rows]
    best_random = max(random_rows, key=lambda r: r["macro_f1"])
    best_search = max(search_rows, key=lambda r: r["macro_f1"])
    summary = {
        "evaluations": len(rows), "unique_architectures": len(unique),
        "random": {"n": len(random_rows), "best_f1": best_random["macro_f1"],
                   "best_architecture": best_random["architecture"], "best_params": best_random["parameters"],
                   "median_f1": float(np.median(rand_f1)), "mean_f1": float(rand_f1.mean())},
        "search": {"n": len(search_rows), "best_f1": best_search["macro_f1"],
                   "best_architecture": best_search["architecture"], "best_params": best_search["parameters"],
                   "median_f1": float(np.median(search_f1)), "mean_f1": float(search_f1.mean())},
        "search_above_best_random": int((search_f1 > best_random["macro_f1"]).sum()),
        "random_on_joint_front": sum(not dominated(p, rand_pts + search_pts) for p in rand_pts),
        "search_on_joint_front": sum(not dominated(p, rand_pts + search_pts) for p in search_pts),
        "hypervolume_f1_logparams": {"random": hypervolume(rand_pts), "search": hypervolume(search_pts)},
        "expected_best_of_k_random_f1": {str(k): best_of_k(rand_f1, k) for k in (8, 16, 50, 200)},
        "note": "best_of_k resamples the random set with replacement, so it cannot exceed the best "
                "random sample; values for k > n are optimistic lower bounds only.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "candidates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
