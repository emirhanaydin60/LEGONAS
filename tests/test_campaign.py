from pathlib import Path

import csv
import json
from pathlib import Path
import time

from nas.campaign import ResourceMonitor, build_campaign_reports, campaign_plan
from nas.config import load_config


def test_extended_campaign_plan_preserves_requested_budget_and_train_only_data():
    root = Path(__file__).resolve().parents[1]
    plan = campaign_plan(root / "configs" / "cifar10_extended_nas.yaml")

    assert plan["architecture_count"] == 524_288
    assert len(plan["runs"]) == 6
    assert [(item["algorithm"], item["seed"]) for item in plan["runs"]] == [
        ("evolution", 11), ("evolution", 23), ("evolution", 42),
        ("nsga2", 11), ("nsga2", 23), ("nsga2", 42),
    ]
    assert all(item["expected_proposals"] == 400 for item in plan["runs"])
    assert sum(item["expected_proposals"] for item in plan["runs"]) == 2400
    assert len({tuple(item["config"]["fitness"]["pareto_reference"])
                for item in plan["runs"] if item["algorithm"] == "nsga2"}) == 1
    for item in plan["runs"]:
        config = item["config"]
        assert config["dataset"]["download"] is False
        assert config["dataset"]["name"] == "cifar10"
        assert config["dataset"]["split_seed"] == 42
        assert config["training"]["epochs"] == 100
        assert config["training"]["early_stopping"]["monitor"] == "validation_loss"
        assert config["training"]["early_stopping"]["mode"] == "min"
        assert config["training"]["early_stopping"]["patience"] == 8
        assert config["training"]["early_stopping"]["min_delta"] == .001
        assert config["training"]["checkpoint_monitor"] == "validation_loss"
        assert config["dataset"]["batch_size"] == 32
        assert config["dataset"]["loss"]["class_weights"] == {
            "strategy": "effective_number", "beta": .999, "normalization": "mean_one",
        }
        assert config["search"]["population"] == 8
        assert config["search"]["iterations"] == 50
        assert config["search"]["early_stopping"] == {
            "enabled": True, "min_iterations": 10, "patience": 6, "min_delta": .001,
        }


def test_cifar10_pilot_plan_is_two_algorithms_at_seed_11_without_training_changes():
    root = Path(__file__).resolve().parents[1]
    pilot_path = root / "configs" / "cifar10_nas_pilot.yaml"
    plan = campaign_plan(pilot_path)
    base = campaign_plan(root / "configs" / "cifar10_extended_nas.yaml")
    pilot_raw = load_config(pilot_path)
    base_raw = load_config(root / "configs" / "cifar10_extended_nas.yaml")

    assert [(run["algorithm"], run["seed"]) for run in plan["runs"]] == [
        ("evolution", 11), ("nsga2", 11)]
    assert [run["expected_proposals"] for run in plan["runs"]] == [32, 32]
    assert sum(run["expected_proposals"] for run in plan["runs"]) == 64
    assert all(run["config"]["dataset"]["download"] is False for run in plan["runs"])
    assert all(run["config"]["dataset"]["split_seed"] == 42 for run in plan["runs"])
    assert all(run["config"]["training"] == base["runs"][0]["config"]["training"]
               for run in plan["runs"])
    assert pilot_raw["training"] == base_raw["training"]
    assert pilot_raw["model"] == base_raw["model"]
    assert pilot_raw["search_space"] == base_raw["search_space"]
    pilot_dataset = {key: value for key, value in pilot_raw["dataset"].items()
                     if key != "loss"}
    base_dataset = {key: value for key, value in base_raw["dataset"].items()
                    if key != "loss"}
    assert pilot_dataset == base_dataset
    assert pilot_raw["dataset"]["loss"]["class_weights"] == {
        "strategy": "effective_number", "beta": .999, "normalization": "mean_one",
    }


def test_campaign_reports_write_candidate_pareto_frequency_and_runtime_tables(tmp_path):
    root = tmp_path
    experiment_specs = (
        ("evolution", 11, [
            ("light", "residual", "residual", "residual", "residual", .6, .8, 1000, 2000),
        ]),
        ("nsga2", 11, [
            ("repvit", "resnest", "fused_mbconv", "mixnet", "pplcnetv2", .8, .5, 1200, 2400),
            ("inception", "fasternet", "convnextv2", "ghost_bottleneck",
             "shufflenetv2", .7, .4, 900, 1800),
        ]),
    )
    run_states = []
    for algorithm, seed, rows in experiment_specs:
        experiment = root / algorithm / f"seed_{seed}" / f"experiment_{algorithm}"
        experiment.mkdir(parents=True)
        (experiment / "experiment.json").write_text(json.dumps({
            "status": "completed", "config_sha256": f"{seed:064x}",
            "data_fingerprint": "a" * 64, "duration_seconds": 30,
        }), encoding="utf-8")
        (experiment / "summary.json").write_text(json.dumps({
            "evaluations": len(rows), "training_runs": len(rows), "cache_hits": 0,
            "total_training_epochs": len(rows), "total_training_seconds": 5,
            "configured_max_iterations": 50, "completed_iterations": len(rows),
            "configured_population_size": 8, "early_stopping_enabled": True,
            "early_stopping_triggered": False, "early_stopping_patience": 6,
            "early_stopping_min_iterations": 10, "early_stopping_min_delta": .001,
            "best_hypervolume": .2 if algorithm == "nsga2" else None,
            "hypervolume_reference_point": [1, 1, 1, 1],
            "hypervolume_outside_reference_count": 0, "stop_reason": "maximum_iterations",
            "average_candidate_epochs": 1, "average_candidate_evaluation_seconds": 5,
            "estimated_runtime_at_max_iterations_seconds": 50,
            "estimated_time_saved_seconds": 0,
            "best_macro_f1": max(row[5] for row in rows),
            "best_loss": min(row[6] for row in rows),
            "min_parameters": min(row[7] for row in rows),
            "min_flops": min(row[8] for row in rows),
        }), encoding="utf-8")
        fields = [
            "run_id", "algorithm", "search_seed", "training_seed", "architecture_id",
            "evaluation_id", "stem", "stage1", "stage2", "stage3", "stage4",
            "macro_f1", "accuracy", "balanced_accuracy", "loss", "parameters",
            "training_parameters", "inference_parameters", "flops", "best_epoch",
            "stopping_epoch", "total_epochs", "training_duration_seconds",
            "latency_mean_ms", "latency_std_ms", "peak_gpu_allocated_bytes",
            "peak_gpu_reserved_bytes", "cache_hit",
        ]
        with (experiment / "results.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for index, row in enumerate(rows):
                stem, stage1, stage2, stage3, stage4, f1, loss, params, flops = row
                writer.writerow({
                    "run_id": f"run_{index}", "algorithm": algorithm, "search_seed": seed,
                    "training_seed": seed, "architecture_id": f"architecture_{index}",
                    "evaluation_id": f"evaluation_{index}", "stem": stem, "stage1": stage1,
                    "stage2": stage2, "stage3": stage3, "stage4": stage4,
                    "macro_f1": f1, "accuracy": f1, "balanced_accuracy": f1, "loss": loss,
                    "parameters": params, "training_parameters": params,
                    "inference_parameters": params - 1, "flops": flops, "best_epoch": 1,
                    "stopping_epoch": 1, "total_epochs": 1,
                    "training_duration_seconds": 5, "latency_mean_ms": 3,
                    "latency_std_ms": .1, "peak_gpu_allocated_bytes": 100,
                    "peak_gpu_reserved_bytes": 200, "cache_hit": False,
                })
        run_states.append({"algorithm": algorithm, "seed": seed, "status": "completed",
                           "experiment_path": str(experiment)})
    status = {"config_fingerprint": "b" * 64, "status": "completed", "runs": run_states}

    result = build_campaign_reports(root, status)
    assert result == {"candidate_count": 3, "pareto_count": 2,
                      "completed_runs": 2, "proposals_completed": 3}
    for name in ("candidate_summary.csv", "run_summary.csv", "pareto_front.csv",
                 "architecture_frequency.csv", "training_duration.csv", "resource_usage.csv"):
        assert (root / "analysis" / name).is_file()
    for name in ("final_report.md", "executive_summary.md", "architecture_analysis.md",
                 "reproducibility_report.md"):
        assert (root / "reports" / name).is_file()
    with (root / "analysis" / "run_summary.csv").open(
            newline="", encoding="utf-8") as file:
        run_summary = list(csv.DictReader(file))
    assert run_summary[0]["configured_max_iterations"] == "50"
    assert run_summary[0]["early_stopping_enabled"] == "True"
    assert run_summary[0]["stop_reason"] == "maximum_iterations"


def test_resource_monitor_records_system_metrics_without_nvidia_smi(tmp_path, monkeypatch):
    import nas.campaign as campaign

    monkeypatch.setattr(campaign.shutil, "which", lambda command: None)
    with ResourceMonitor(tmp_path, interval_seconds=.01):
        time.sleep(.025)
    with (tmp_path / "logs" / "system_resources.csv").open(
            newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) >= 2
    assert rows[-1]["ram_total_bytes"]
    assert rows[-1]["process_rss_bytes"]
    assert rows[-1]["gpu_status"] == "unavailable"
