import json

import pytest
import yaml

from nas.comparison import compare
from nas.medical import digest


def experiment(root, algorithm, seed, batch=2):
    path = root / f"{algorithm}-{seed}"
    path.mkdir()
    state = {"status": "completed", "duration_seconds": 10, "environment": {"device": "cpu"},
             "search_space_version": "1", "data_fingerprint": f"data-{seed}"}
    summary = {"evaluations": 4, "best_macro_f1": .5, "best_loss": 1, "min_parameters": 10,
               "min_flops": 20, "total_training_seconds": 8, "total_training_epochs": 4,
               "unique_genomes": 4, "pareto_run_ids": ["one"],
               "pareto_objectives": [[-.5, 1, 10, 20]]}
    config = {"seed": seed, "dataset": {"batch_size": batch},
              "search": {"algorithm": algorithm, "population": 4},
              "fitness": {"bounds": {"macro_f1": [0, 1], "loss": [0, 2],
                                     "parameters": [0, 20], "flops": [0, 40]}}}
    (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    state["config_sha256"] = digest(path / "config.yaml").hex()
    (path / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_paired_comparison_and_mismatch(tmp_path):
    a = experiment(tmp_path, "gwo", 1)
    b = experiment(tmp_path, "nsga2", 1)
    config = yaml.safe_load((b / "config.yaml").read_text())
    config["search"].update(crossover_probability=.7, mutation_probability=.2)
    (b / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    state = json.loads((b / "experiment.json").read_text())
    state["config_sha256"] = digest(b / "config.yaml").hex()
    (b / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    result = compare([a, b])
    assert result["seeds"] == [1]
    assert result["aggregate"]["gwo"]["best_macro_f1"] == {"mean": .5, "std": 0}
    assert result["aggregate"]["gwo"]["hypervolume"]["mean"] == pytest.approx(.5 ** 4)
    c = experiment(tmp_path, "gwo", 2)
    with pytest.raises(ValueError, match="same seed"):
        compare([a, b, c])
    d = experiment(tmp_path, "pso", 1, batch=8)
    with pytest.raises(ValueError, match="settings"):
        compare([a, d])
    state = json.loads((b / "experiment.json").read_text())
    state["data_fingerprint"] = "different-data"
    (b / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="Search data"):
        compare([a, b])


def test_paired_comparison_allows_split_seeds_derived_from_each_run_seed(tmp_path):
    paths = [experiment(tmp_path, algorithm, seed) for algorithm in ("evolution", "nsga2")
             for seed in (1, 2)]
    for path in paths:
        config = yaml.safe_load((path / "config.yaml").read_text())
        config["dataset"]["split_seed"] = config["seed"]
        (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        state = json.loads((path / "experiment.json").read_text())
        state["config_sha256"] = digest(path / "config.yaml").hex()
        (path / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    assert compare(paths)["seeds"] == [1, 2]


def test_paired_comparison_rejects_different_actual_proposal_budgets(tmp_path):
    a = experiment(tmp_path, "evolution", 1)
    b = experiment(tmp_path, "nsga2", 1)
    summary_path = b / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["evaluations"] = 5
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="proposal budget"):
        compare([a, b])
