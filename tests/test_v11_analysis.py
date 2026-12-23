import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analysis.rank_stability import main  # noqa: E402
from analysis import zero_cost_proxies  # noqa: E402


def make_experiment(root, candidates, duplicates=None):
    experiment = root / "experiment_synthetic"
    experiment.mkdir(parents=True)
    rows = []
    duplicates = duplicates or []
    for index, candidate in enumerate(candidates):
        evaluation_id = candidate.get("evaluation_id", f"eval-{index:02d}")
        run_id = f"run_{evaluation_id}"
        run_dir = experiment / run_id
        run_dir.mkdir()
        epochs = candidate["epochs"]
        final_f1 = candidate["final_f1"]
        history_f1 = candidate.get(
            "history_f1", [final_f1 * (epoch + 1) / epochs for epoch in range(epochs)]
        )
        history_loss = candidate.get(
            "history_loss", [1.0 - 0.01 * epoch for epoch in range(epochs)]
        )
        pd.DataFrame({
            "epoch": range(1, epochs + 1),
            "train_loss": [1.2] * epochs,
            "validation_loss": history_loss,
            "train_macro_f1": history_f1,
            "validation_macro_f1": history_f1,
            "learning_rate": [0.001] * epochs,
        }).to_csv(run_dir / "history.csv", index=False)
        (run_dir / "metrics.json").write_text(
            json.dumps({"macro_f1": final_f1, "total_epochs": epochs}),
            encoding="utf-8",
        )
        rows.append({
            "run_id": run_id,
            "algorithm": candidate.get("algorithm", "nsga2"),
            "evaluation_id": evaluation_id,
            "macro_f1": final_f1,
            "total_epochs": epochs,
            "training_duration_seconds": candidate.get("duration", epochs * 10.0),
            "cache_hit": False,
        })
    for duplicate in duplicates:
        rows.append(duplicate)
    with (experiment / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return experiment


def run_analysis(experiment, output):
    assert main([str(experiment), "--output", str(output)]) == 0
    frame = pd.read_csv(output / "rank_stability.csv")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    return frame, summary


def test_rank_perfect_order_has_unit_spearman_and_kendall(tmp_path):
    candidates = [
        {
            "evaluation_id": f"eval-{i}",
            "final_f1": 0.6 + i * 0.05,
            "epochs": 3,
            "history_f1": [0.4 + i * 0.05, 0.5 + i * 0.05, 0.6 + i * 0.05],
            "history_loss": [1.0 - i * 0.1] * 3,
        }
        for i in range(4)
    ]
    experiment = make_experiment(tmp_path, candidates)
    frame, _ = run_analysis(experiment, tmp_path / "report")
    row = frame.query(
        "algorithm_group == 'pooled' and k == 1 and signal == 'validation_macro_f1'"
    ).iloc[0]
    assert row["rho"] == 1.0
    assert row["kendall_tau"] == 1.0


def test_rank_cache_hit_is_deduplicated_and_resolved_to_training_run(tmp_path):
    candidates = [
        {"evaluation_id": f"eval-{i}", "final_f1": 0.7 + i * 0.03, "epochs": 2}
        for i in range(3)
    ]
    duplicate = {
        "run_id": "run_missing_cache_copy",
        "algorithm": "nsga2",
        "evaluation_id": "eval-1",
        "macro_f1": 0.73,
        "total_epochs": 2,
        "training_duration_seconds": 20.0,
        "cache_hit": True,
    }
    experiment = make_experiment(tmp_path, candidates, [duplicate])
    frame, summary = run_analysis(experiment, tmp_path / "report")
    row = frame.query("algorithm_group == 'pooled' and k == 1").iloc[0]
    assert row["n_candidates"] == 3
    assert summary["candidate_counts"]["pooled"] == 3
    assert summary["cache_hit_rows_resolved"] == 1


def test_rank_shorter_histories_are_marked_as_subset_after_global_k(tmp_path):
    candidates = [
        {"evaluation_id": "eval-2", "final_f1": 0.72, "epochs": 2},
        {"evaluation_id": "eval-3", "final_f1": 0.75, "epochs": 3},
        {"evaluation_id": "eval-4", "final_f1": 0.78, "epochs": 4},
    ]
    experiment = make_experiment(tmp_path, candidates)
    frame, summary = run_analysis(experiment, tmp_path / "report")
    at_k = frame.query(
        "algorithm_group == 'pooled' and k == 2 and signal == 'validation_macro_f1'"
    ).iloc[0]
    after_k = frame.query(
        "algorithm_group == 'pooled' and k == 3 and signal == 'validation_macro_f1'"
    ).iloc[0]
    assert summary["K"] == 2
    assert at_k["subset_flag"] == False  # noqa: E712
    assert at_k["n_candidates"] == 3
    assert after_k["subset_flag"] == True  # noqa: E712
    assert after_k["n_candidates"] == 2


def test_rank_budget_fraction_is_one_at_maximum_epoch(tmp_path):
    candidates = [
        {"evaluation_id": "eval-short", "final_f1": 0.71, "epochs": 2, "duration": 30.0},
        {"evaluation_id": "eval-long", "final_f1": 0.79, "epochs": 4, "duration": 100.0},
    ]
    experiment = make_experiment(tmp_path, candidates)
    frame, _ = run_analysis(experiment, tmp_path / "report")
    row = frame.query(
        "algorithm_group == 'pooled' and k == 4 and signal == 'validation_macro_f1'"
    ).iloc[0]
    assert row["budget_fraction"] == 1.0


def test_zero_cost_proxy_scores_are_finite_for_small_genome():
    import torch

    genome = zero_cost_proxies.Genome(
        "patchify", "mobilenetv4_uib", "convnext", "convnextv2", "ghost_bottleneck"
    )
    model_config = zero_cost_proxies.resolve_model_config()
    images = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([1, 7])
    scores = zero_cost_proxies.calculate_proxies(
        genome, model_config, images, labels, seed=0, device="cpu"
    )
    assert set(scores) == {
        "grad_norm", "snip", "synflow", "naswot", "zico"
    }
    assert all(np.isfinite(value) for value in scores.values())


def test_zero_cost_proxy_run_is_resumable(tmp_path, monkeypatch):
    import yaml

    candidates = tmp_path / "candidates.csv"
    with candidates.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "evaluation_id", "stem", "stage1", "stage2", "stage3", "stage4",
                "macro_f1", "parameters", "flops",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "evaluation_id": "synthetic-eval",
            "stem": "patchify",
            "stage1": "mobilenetv4_uib",
            "stage2": "convnext",
            "stage3": "convnextv2",
            "stage4": "ghost_bottleneck",
            "macro_f1": 0.8,
            "parameters": 1000,
            "flops": 2000,
        })
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": zero_cost_proxies.resolve_model_config(),
        "dataset": {
            "name": "synthetic",
            "num_classes": 10,
            "input_size": 224,
            "batch_size": 2,
            "train_samples": 4,
            "val_samples": 2,
            "num_workers": 0,
        },
    }), encoding="utf-8")
    monkeypatch.setattr(
        zero_cost_proxies,
        "calculate_proxies",
        lambda *args, **kwargs: {name: 1.0 for name in zero_cost_proxies.PROXIES},
    )
    arguments = [
        "--candidates", str(candidates),
        "--config", str(config_path),
        "--output", str(tmp_path / "results"),
        "--limit", "1",
        "--init-seeds", "1",
        "--batch-size", "2",
        "--device", "cpu",
    ]
    assert zero_cost_proxies.main(arguments) == 0
    result_path = tmp_path / "results" / "proxies.csv"
    first_contents = result_path.read_text(encoding="utf-8")
    assert zero_cost_proxies.main(arguments) == 0
    assert result_path.read_text(encoding="utf-8") == first_contents
