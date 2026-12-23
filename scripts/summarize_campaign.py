"""Read-only summary of a finished NSGA-II + Evolution campaign.

Reads each experiment's results.csv (never writes into the experiment folder)
and writes compact, Git-trackable tables and one Pareto plot. Future sessions
should read these outputs instead of the raw experiment directories.

Usage:
    python -I scripts/summarize_campaign.py <campaign_dir> <output_dir>
"""

import glob
import json
import os
import sys

import pandas as pd

GENES = ["stem", "stage1", "stage2", "stage3", "stage4"]
COLUMNS = ["algorithm"] + GENES + [
    "macro_f1", "accuracy", "loss", "parameters", "inference_parameters", "flops",
    "latency_mean_ms", "best_epoch", "total_epochs", "training_duration_seconds",
    "fitness", "run_id", "evaluation_id",
]


def load(campaign_dir):
    frames = {}
    patterns = {
        "nsga2": "study_nsga2-*/experiment_*/results.csv",
        "evolution": "evolution/study_evolution-*/experiment_*/results.csv",
    }
    for name, pattern in patterns.items():
        found = glob.glob(os.path.join(campaign_dir, pattern))
        if len(found) != 1:
            raise SystemExit(f"{name}: expected one results.csv, found {found}")
        frames[name] = pd.read_csv(found[0])
    return frames


def pareto_mask(frame):
    """Non-dominated rows for (max macro_f1, min parameters, min flops)."""
    values = frame[["macro_f1", "parameters", "flops"]].to_numpy()
    keep = []
    for i, (f1, p, fl) in enumerate(values):
        dominated = any(
            o_f1 >= f1 and o_p <= p and o_fl <= fl and (o_f1 > f1 or o_p < p or o_fl < fl)
            for j, (o_f1, o_p, o_fl) in enumerate(values) if j != i
        )
        keep.append(not dominated)
    return keep


def main(campaign_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    frames = load(campaign_dir)
    summary = {}
    unique = []
    for name, frame in frames.items():
        trained = frame[~frame.cache_hit.astype(bool)]
        dedup = frame.drop_duplicates("evaluation_id")
        unique.append(dedup)
        summary[name] = {
            "proposals": int(len(frame)),
            "cache_hits": int(frame.cache_hit.astype(bool).sum()),
            "unique_evaluations": int(len(dedup)),
            "training_gpu_hours": round(float(trained.training_duration_seconds.sum()) / 3600, 2),
            "mean_epochs_per_candidate": round(float(dedup.total_epochs.mean()), 2),
            "best_macro_f1": round(float(dedup.macro_f1.max()), 6),
            "median_macro_f1": round(float(dedup.macro_f1.median()), 6),
            "min_parameters": int(dedup.parameters.min()),
            "best_so_far_macro_f1_by_proposal": [
                round(float(v), 6) for v in frame.macro_f1.cummax().iloc[[7, 15, 31, 63, len(frame) - 1]]
            ],
        }
        runner = os.path.join(campaign_dir, "runner_summary.json" if name == "nsga2" else "evolution/runner_summary.json")
        if os.path.exists(runner):
            with open(runner, encoding="utf-8") as handle:
                search = json.load(handle).get("search_summary", {})
            summary[name]["stop_reason"] = search.get("early_stopping_state", {}).get("early_stopping_stop_reason")
            summary[name]["completed_iterations"] = search.get("completed_iterations")
            if "best_hypervolume" in search:
                summary[name]["best_hypervolume"] = search["best_hypervolume"]

    candidates = pd.concat(unique, ignore_index=True)
    candidates = candidates[[c for c in COLUMNS if c in candidates.columns]]
    candidates = candidates.sort_values("macro_f1", ascending=False)
    candidates.to_csv(os.path.join(output_dir, "candidates_unique.csv"), index=False)

    front = candidates[pareto_mask(candidates)].sort_values("parameters")
    front.to_csv(os.path.join(output_dir, "pareto_f1_params_flops.csv"), index=False)

    top = candidates.head(20)
    summary["top20_block_frequency"] = {gene: top[gene].value_counts().to_dict() for gene in GENES}
    summary["combined_pareto_size"] = int(len(front))
    summary["note"] = "Validation-only metrics, one search seed (11). No test partition was used."
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for name, marker in (("nsga2", "o"), ("evolution", "s")):
            part = candidates[candidates.algorithm == name]
            ax.scatter(part.parameters / 1e6, part.macro_f1, s=14, alpha=0.55, marker=marker, label=name)
        ax.plot(front.parameters / 1e6, front.macro_f1, color="black", lw=1, label="combined Pareto (F1, params, FLOPs)")
        ax.set_xlabel("Parameters (M)")
        ax.set_ylabel("Validation Macro-F1")
        ax.set_title("CIFAR-10, search seed 11 (validation only)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "params_vs_f1.png"), dpi=150)
    except ImportError:
        pass
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
