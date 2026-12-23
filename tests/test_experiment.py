import json
from pathlib import Path

import pytest
import torch
import yaml

from nas.experiment import run_search
from nas.finalize import finalize
from nas.search_space import Genome, SEARCH_SPACE_VERSION


def test_search_records_and_failure(tmp_path, monkeypatch):
    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="random", population=1, iterations=1,
                            latency_warmup=0, latency_repeats=1)
    experiment = run_search(config, tmp_path)
    state = json.loads((experiment / "experiment.json").read_text())
    assert state["status"] == "completed"
    assert state["model_implementation_version"] == "2"
    summary = json.loads((experiment / "summary.json").read_text())
    assert summary["evaluations"] == 1
    run = next(experiment.glob("run_*"))
    assert (run / "checkpoint.pt").is_file()
    run_state = json.loads((run / "run.json").read_text())
    assert run_state["model_implementation_version"] == "2"
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["architecture_metadata"] == {
        "architecture_id": run_state["architecture_id"],
        "evaluation_id": run_state["evaluation_id"],
        "search_space_version": SEARCH_SPACE_VERSION,
        "model_implementation_version": "2",
    }
    assert (run / "training_curves.png").is_file()
    assert (run / "confusion_matrix.png").is_file()
    assert json.loads((run / "run.json").read_text())["status"] == "completed"
    second = run_search(config, tmp_path, experiment.parent)
    assert second.parent == experiment.parent and second != experiment
    assert json.loads((experiment.parent / "study.json").read_text())["status"] == "completed"
    final = finalize(run, 1)
    assert json.loads((final / "final.json").read_text())["status"] == "completed"
    assert "test" in json.loads((final / "metrics.json").read_text())
    with monkeypatch.context() as patch:
        patch.setattr("nas.finalize.runtime_environment", lambda device: {"device": "different"})
        with pytest.raises(ValueError, match="environment"):
            finalize(run, 1)
    state["search_space_version"] = "old"
    (experiment / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="search-space version"):
        finalize(run, 1)
    state["search_space_version"] = SEARCH_SPACE_VERSION
    (experiment / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    state["model_implementation_version"] = "old"
    (experiment / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="model implementation"):
        finalize(run, 1)
    state["model_implementation_version"] = "2"
    (experiment / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    with (experiment / "config.yaml").open("a", encoding="utf-8") as file:
        file.write("\n# altered\n")
    with pytest.raises(ValueError, match="configuration"):
        finalize(run, 1)
    config["training"]["epochs"] = 0
    with pytest.raises(ValueError, match="epochs"):
        run_search(config, tmp_path, experiment.parent)
    assert json.loads((experiment.parent / "study.json").read_text())["status"] == "completed"
    readme = (experiment.parent / "README.md").read_text(encoding="utf-8")
    assert "Status: completed" in readme
    config["training"]["epochs"] = 1
    run_search(config, tmp_path, experiment.parent)
    assert json.loads((experiment.parent / "study.json").read_text())["status"] == "completed"
    states = [json.loads(p.read_text())["status"] for p in tmp_path.glob("study_*/experiment_*/experiment.json")]
    assert sorted(states) == ["completed", "completed", "completed"]


def test_finalist_uses_full_budget_with_structured_early_stopping(tmp_path, monkeypatch):
    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    config["training"]["early_stopping"] = {"enabled": True, "monitor": "validation_loss",
                                            "mode": "min", "patience": 1}
    monkeypatch.setattr("nas.experiment.evolution.search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    experiment = run_search(config, tmp_path)
    monkeypatch.setattr("nas.training.run_epoch",
                        lambda *args, **kwargs: {"loss": 1.0, "macro_f1": .5,
                                                 "confusion_matrix": [[1, 0], [0, 1]]})
    final = finalize(next(experiment.glob("run_*")), 3)
    assert len(json.loads((final / "history.json").read_text())) == 3


def test_evolution_and_nsga2_share_candidate_cache(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=2, iterations=1,
                            latency_warmup=0, latency_repeats=1)
    genome = Genome.decode([0] * 5)
    trained = []
    real_train = module.train

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: [evaluator(genome), evaluator(genome)])
    monkeypatch.setattr(module.nsga2, "search",
                        lambda evaluator, **kwargs: [evaluator(genome), evaluator(genome)])
    first = run_search(config, tmp_path)
    config["search"]["algorithm"] = "nsga2"
    config["search"]["seed"] = 99
    second = run_search(config, tmp_path)
    assert len(trained) == 1
    summaries = [json.loads((path / "summary.json").read_text()) for path in (first, second)]
    assert [(s["training_runs"], s["cache_hits"]) for s in summaries] == [(1, 1), (0, 2)]
    assert summaries[0]["fitness_protocol"]["mode"] == "weighted"
    assert summaries[0]["fitness_protocol"]["direction"] == "minimize"
    assert summaries[1]["fitness_protocol"]["mode"] == "multiobjective"
    assert summaries[1]["fitness_protocol"]["weights_applied"] is False
    assert set(summaries[0]["fitness_component_ranges"]) == {
        "macro_f1", "loss", "parameters", "flops",
    }
    runs = [json.loads(path.read_text()) for experiment in (first, second)
            for path in experiment.glob("run_*/run.json")]
    assert len({run["evaluation_id"] for run in runs}) == 1
    assert sum(run["cache_hit"] for run in runs) == 3
    assert all((path.parent / "checkpoint.pt").is_file() for experiment in (first, second)
               for path in experiment.glob("run_*/run.json"))
    evolution_metrics = json.loads(next(first.glob("run_*/metrics.json")).read_text())
    nsga_metrics = json.loads(next(second.glob("run_*/metrics.json")).read_text())
    assert set(evolution_metrics["fitness_components"]) == {
        "macro_f1", "loss", "parameters", "flops",
    }
    assert set(evolution_metrics["fitness_normalized_components"]) == {
        "macro_f1", "loss", "parameters", "flops",
    }
    assert "fitness" not in nsga_metrics


@pytest.mark.parametrize("changed_source", ["advanced_blocks.py", "campaign.py",
                                             "early_stopping.py", "evolution.py",
                                             "nsga2.py", "experiment.py", "training.py",
                                             "losses.py", "preprocessing.py", "models.py", "config.py",
                                             "cache.py", "checkpoint.py"])
def test_cache_misses_when_candidate_evaluation_source_changes(tmp_path, monkeypatch, changed_source):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    trained = []
    real_train, real_hash = module.train, module.file_hash

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(module, "train", counted_train)
    first = run_search(config, tmp_path)
    first_state = json.loads((next(first.glob("run_*")) / "run.json").read_text())
    old_entry = tmp_path / ".evaluation_cache" / "entries" / f'{first_state["evaluation_id"]}.json'
    original_entry = old_entry.read_bytes()
    monkeypatch.setattr(module, "file_hash",
                        lambda path: "f" * 64 if Path(path).name == changed_source else real_hash(path))
    second = run_search(config, tmp_path)
    second_state = json.loads((next(second.glob("run_*")) / "run.json").read_text())
    assert len(trained) == 2 and not second_state["cache_hit"]
    assert first_state["evaluation_id"] != second_state["evaluation_id"]
    assert old_entry.read_bytes() == original_entry


def test_protocol3_cache_record_is_preserved_but_not_reused(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    trained = []
    real_train = module.train
    real_sources = module.evaluation_source_hashes

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(module, "train", counted_train)
    with monkeypatch.context() as legacy:
        legacy.setattr(module, "CANDIDATE_EVALUATION_PROTOCOL", 3)
        legacy.setattr(module, "evaluation_source_hashes",
                       lambda root: {name: value for name, value in real_sources(root).items()
                                     if name in {"data.py", "evaluation.py", "flops.py", "losses.py",
                                                 "medical.py", "models.py", "preprocessing.py",
                                                 "provenance.py", "search_space.py", "training.py"}})
        first = run_search(config, tmp_path)
    first_state = json.loads((next(first.glob("run_*")) / "run.json").read_text())
    old_entry = tmp_path / ".evaluation_cache" / "entries" / f'{first_state["evaluation_id"]}.json'
    original_entry = old_entry.read_bytes()
    second = run_search(config, tmp_path)
    second_state = json.loads((next(second.glob("run_*")) / "run.json").read_text())
    assert len(trained) == 2 and not second_state["cache_hit"]
    assert first_state["evaluation_id"] != second_state["evaluation_id"]
    assert old_entry.read_bytes() == original_entry


def test_protocol5_cache_record_is_preserved_but_not_reused(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    trained = []
    real_train = module.train
    with monkeypatch.context() as legacy:
        legacy.setattr(module, "CANDIDATE_EVALUATION_PROTOCOL", 5)

        def counted_train(*args, **kwargs):
            trained.append(1)
            return real_train(*args, **kwargs)

        legacy.setattr(module, "train", counted_train)
        first = run_search(config, tmp_path)
    first_state = json.loads((next(first.glob("run_*")) / "run.json").read_text())
    old_entry = tmp_path / ".evaluation_cache" / "entries" / f'{first_state["evaluation_id"]}.json'
    original_entry = old_entry.read_bytes()
    monkeypatch.setattr(module, "train", counted_train)
    second = run_search(config, tmp_path)
    second_state = json.loads((next(second.glob("run_*")) / "run.json").read_text())
    assert len(trained) == 2 and not second_state["cache_hit"]
    assert first_state["evaluation_id"] != second_state["evaluation_id"]
    assert old_entry.read_bytes() == original_entry


@pytest.mark.parametrize("change_during", ["before_hit", "during_training"])
def test_search_rejects_source_changes_during_evaluation(tmp_path, monkeypatch, change_during):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    real_train, real_hash = module.train, module.file_hash
    changed = False
    trained = []

    def source_hash(path):
        return "f" * 64 if changed and Path(path).name == "experiment.py" else real_hash(path)

    def counted_train(*args, **kwargs):
        nonlocal changed
        trained.append(1)
        result = real_train(*args, **kwargs)
        if change_during == "during_training":
            changed = True
        return result

    def search(evaluator, **kwargs):
        nonlocal changed
        if change_during == "before_hit":
            changed = True
        return evaluator(Genome.decode([0] * 5))

    monkeypatch.setattr(module, "file_hash", source_hash)
    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    if change_during == "before_hit":
        first = run_search(config, tmp_path)
        state = json.loads((next(first.glob("run_*")) / "run.json").read_text())
        old_entry = tmp_path / ".evaluation_cache" / "entries" / f'{state["evaluation_id"]}.json'
        original_entry = old_entry.read_bytes()
        monkeypatch.setattr(module.evolution, "search", search)
    with pytest.raises(RuntimeError, match="source files changed during the search"):
        run_search(config, tmp_path)
    assert len(trained) == 1
    if change_during == "before_hit":
        assert old_entry.read_bytes() == original_entry
    else:
        entries = list((tmp_path / ".evaluation_cache" / "entries").glob("*.json"))
        assert len(entries) == 1
        assert json.loads(entries[0].read_text())["status"] == "failed"


def test_cache_reuses_training_across_latency_setting_changes(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            measure_latency=True, latency_batch_size=1,
                            latency_warmup=0, latency_repeats=1)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    real_train = module.train
    trained, measurements = [], []

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    def measured(model, input_shape, warmup, repeats):
        measurements.append((input_shape[0], warmup, repeats))
        return {"milliseconds_per_batch": float(repeats),
                "standard_deviation_milliseconds_per_batch": 0.0,
                "device": str(next(model.parameters()).device),
                "input_shape": list(input_shape), "warmup": warmup, "repeats": repeats}

    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(module, "latency", measured)
    first = run_search(config, tmp_path)
    config["search"].update(latency_batch_size=2, latency_warmup=1, latency_repeats=2)
    second = run_search(config, tmp_path)
    config["search"]["measure_latency"] = False
    third = run_search(config, tmp_path)
    config["search"].update(measure_latency=True, latency_batch_size=1, latency_warmup=0, latency_repeats=1)
    fourth = run_search(config, tmp_path)
    assert len(trained) == 1
    assert measurements == [(1, 0, 1), (2, 1, 2)]
    runs = [next(path.glob("run_*")) for path in (first, second, third, fourth)]
    states = [json.loads((run / "run.json").read_text()) for run in runs]
    metrics = [json.loads((run / "metrics.json").read_text()) for run in runs]
    assert len({state["evaluation_id"] for state in states}) == 1
    assert [state["cache_hit"] for state in states] == [False, True, True, True]
    assert [state["latency_source"] for state in states] == [
        "measured", "remeasured", "disabled", "cached"]
    assert [item["latency"]["repeats"] if item["latency"] else None for item in metrics] == [1, 2, None, 1]


@pytest.mark.parametrize("requested_device", ["cuda", "cuda:0"])
def test_cuda_latency_cache_uses_actual_device(tmp_path, monkeypatch, requested_device):
    import torch
    import nas.experiment as module

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["device"] = requested_device
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            measure_latency=True, latency_warmup=0, latency_repeats=1)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    first = run_search(config, tmp_path)
    second = run_search(config, tmp_path)
    first_run = next(first.glob("run_*"))
    second_run = next(second.glob("run_*"))
    metrics = json.loads((first_run / "metrics.json").read_text())
    state = json.loads((second_run / "run.json").read_text())
    environment = json.loads((first / "experiment.json").read_text())["environment"]
    expected_device = f"cuda:{torch.cuda.current_device()}"
    assert metrics["latency"]["device"] == environment["device"] == expected_device
    assert state["cache_hit"] and state["training_seconds"] == 0


def test_evaluation_source_hashes_include_new_nested_modules(tmp_path):
    from nas.experiment import evaluation_source_hashes

    (tmp_path / "existing.py").write_text("value = 1\n", encoding="utf-8")
    initial = evaluation_source_hashes(tmp_path)
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "new.py").write_text("value = 2\n", encoding="utf-8")
    updated = evaluation_source_hashes(tmp_path)
    assert set(initial) == {"existing.py"}
    assert set(updated) == {"existing.py", "nested/new.py"}
    assert initial["existing.py"] == updated["existing.py"]


def test_cache_measures_latency_when_original_evaluation_disabled_it(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            measure_latency=False, latency_warmup=0, latency_repeats=1)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    trained = []
    real_train = module.train

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(module, "train", counted_train)
    run_search(config, tmp_path)
    config["search"]["measure_latency"] = True
    experiment = run_search(config, tmp_path)
    run = next(experiment.glob("run_*"))
    state = json.loads((run / "run.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert len(trained) == 1 and state["cache_hit"] and state["latency_source"] == "remeasured"
    assert metrics["latency"]["repeats"] == 1


def test_cache_ignores_test_only_synthetic_dataset_settings(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    trained = []
    real_train = module.train

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(module, "train", counted_train)
    first = run_search(config, tmp_path)
    config["dataset"]["test_samples"] = 99
    second = run_search(config, tmp_path)
    states = [json.loads((next(path.glob("run_*")) / "run.json").read_text())
              for path in (first, second)]
    assert len(trained) == 1 and states[1]["cache_hit"]
    assert states[0]["evaluation_id"] == states[1]["evaluation_id"]


def test_cifar_cache_config_uses_content_not_storage_location():
    from nas.experiment import evaluation_dataset_config

    original = {"name": "cifar10", "root": "first", "download": False,
                "interpolation": "bicubic", "batch_size": 4}
    moved = {**original, "root": "second", "download": True}
    assert evaluation_dataset_config(original) == evaluation_dataset_config(moved)
    assert evaluation_dataset_config(original) != evaluation_dataset_config({**moved, "batch_size": 8})


@pytest.mark.parametrize("algorithm", ["evolution", "nsga2"])
@pytest.mark.parametrize("enabled", [False, True])
def test_search_resume_replays_completed_proposals(tmp_path, monkeypatch, algorithm, enabled):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm=algorithm, population=2, iterations=1,
                            latency_warmup=0, latency_repeats=1)
    config["cache"] = {"enabled": enabled}
    genome = Genome.decode([0] * 5)
    interrupted = [True]
    trained = []
    real_train = module.train

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    def proposals(evaluator, **kwargs):
        evaluator(genome)
        if interrupted[0]:
            interrupted[0] = False
            raise RuntimeError("simulated interruption")
        evaluator(genome)

    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(getattr(module, algorithm), "search", proposals)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_search(config, tmp_path)
    experiment = next(tmp_path.glob("study_*/experiment_*"))
    prior_duration = json.loads((experiment / "experiment.json").read_text())["duration_seconds"]
    first_run = next(experiment.glob("run_*"))
    first_checkpoint = (first_run / "checkpoint.pt").read_bytes()
    resumed_config = {**config, "checkpoint": {"mode": "resume", "experiment_path": str(experiment)}}
    resumed = run_search(resumed_config, tmp_path)
    assert resumed == experiment.resolve()
    assert (first_run / "checkpoint.pt").read_bytes() == first_checkpoint
    assert len(trained) == (1 if enabled else 2)
    summary = json.loads((experiment / "summary.json").read_text())
    assert summary["evaluations"] == 2
    assert summary["cache_hits"] == (1 if enabled else 0)
    state = json.loads((experiment / "experiment.json").read_text())
    assert state["status"] == "completed" and state["duration_seconds"] >= prior_duration


def test_search_recovers_completed_pending_run(tmp_path, monkeypatch, caplog):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            latency_warmup=0, latency_repeats=1)
    config["cache"] = {"enabled": False}
    genome = Genome.decode([0] * 5)
    monkeypatch.setattr(module.evolution, "search", lambda evaluator, **kwargs: evaluator(genome))
    writes = []
    real_write = module.write_json
    real_train = module.train
    trained = []

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    def interrupted_write(path, data):
        if Path(path).name == "search_checkpoint.json" and data.get("records") and not writes:
            writes.append(1)
            raise OSError("journal interruption")
        return real_write(path, data)

    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(module, "write_json", interrupted_write)
    with pytest.raises(OSError, match="journal interruption"):
        run_search(config, tmp_path)
    experiment = next(tmp_path.glob("study_*/experiment_*"))
    run = next(experiment.glob("run_*"))
    assert json.loads((run / "run.json").read_text())["status"] == "completed"
    (experiment / "search_checkpoint.json").write_text("corrupt", encoding="utf-8")
    run_search(config, tmp_path, resume_path=experiment)
    assert len(trained) == 1
    assert "checking backup" in caplog.text
    assert json.loads((experiment / "summary.json").read_text())["evaluations"] == 1


@pytest.mark.parametrize("algorithm", ["evolution", "nsga2"])
def test_real_optimizer_resume_matches_uninterrupted_search(tmp_path, monkeypatch, algorithm):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm=algorithm, population=2, iterations=2,
                            latency_warmup=0, latency_repeats=1)
    real_train = module.train
    calls = []

    def interrupt_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupted candidate")
        return real_train(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(module, "train", interrupt_second)
        with pytest.raises(RuntimeError, match="interrupted candidate"):
            run_search(config, tmp_path)
    interrupted = next(tmp_path.glob("study_*/experiment_*"))
    run_search(config, tmp_path, resume_path=interrupted)
    uninterrupted = run_search(config, tmp_path)
    a = json.loads((interrupted / "search_checkpoint.json").read_text())["records"]
    b = json.loads((uninterrupted / "search_checkpoint.json").read_text())["records"]
    assert len(a) == len(b) == 4
    assert [item["genome"] for item in a] == [item["genome"] for item in b]
    for left, right in zip(a, b):
        for key in ("macro_f1", "loss", "parameters", "flops"):
            assert left["metrics"][key] == right["metrics"][key]
    journal = json.loads((interrupted / "search_checkpoint.json").read_text())
    assert len(journal["generations"]) == 2
    assert all(len(entry["population"]) == 2 and "rng" in entry for entry in journal["generations"])
    if algorithm == "nsga2":
        summary = json.loads((interrupted / "summary.json").read_text())
        assert len(summary["hypervolume_history"]) == len(summary["diversity_history"]) == 2
        assert len(summary["pareto_archive"]) <= config["search"].get("archive_size", 100)


def test_nas_early_stopping_state_resumes_without_retraining_completed_iterations(
        tmp_path, monkeypatch):
    import nas.experiment as module
    import nas.training as training

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(
        algorithm="evolution", population=2, initial_population=2, iterations=8,
        budget=16, measure_latency=False,
        early_stopping={"enabled": True, "min_iterations": 2,
                        "patience": 2, "min_delta": .001})
    config["search_space"] = {
        "stem": ["light"], "stage1": ["residual"], "stage2": ["residual"],
        "stage3": ["residual"], "stage4": ["residual"],
    }
    config["training"]["epochs"] = 1
    real_train = module.train
    real_search = module.evolution.search
    trained = []

    def fake_epoch(*_args, **_kwargs):
        return {
            "loss": 1.0, "macro_f1": .5, "accuracy": .5,
            "balanced_accuracy": .5, "precision_macro": .5,
            "recall_macro": .5, "confusion_matrix": [[1, 1], [1, 1]],
        }

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    interrupt = [True]

    def interrupt_after_generation_two(evaluator, **kwargs):
        callback = kwargs["on_generation"]

        def interrupting_callback(generation, *args):
            should_stop = callback(generation, *args)
            if generation == 2 and interrupt[0]:
                interrupt[0] = False
                raise KeyboardInterrupt
            return should_stop

        kwargs["on_generation"] = interrupting_callback
        return real_search(evaluator, **kwargs)

    monkeypatch.setattr(training, "run_epoch", fake_epoch)
    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(module.evolution, "search", interrupt_after_generation_two)
    with pytest.raises(KeyboardInterrupt):
        run_search(config, tmp_path)

    experiment = next(tmp_path.glob("study_*/experiment_*"))
    journal_path = experiment / "search_checkpoint.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    assert journal["completed_iterations"] == 2
    assert journal["early_stopping_state"]["patience_counter"] == 1
    assert journal["generations"][1]["early_stopping"]["patience_counter"] == 1
    trained_before_resume = len(trained)

    changed = yaml.safe_load(yaml.safe_dump(config))
    changed["search"]["early_stopping"]["patience"] = 3
    changed["checkpoint"] = {"mode": "resume", "experiment_path": str(experiment)}
    with pytest.raises(ValueError, match="configuration"):
        run_search(changed, tmp_path, resume_path=experiment)

    resumed_config = yaml.safe_load(yaml.safe_dump(config))
    resumed_config["checkpoint"] = {"mode": "resume", "experiment_path": str(experiment)}
    resumed = run_search(resumed_config, tmp_path, resume_path=experiment)
    assert resumed == experiment.resolve()
    summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    assert summary["completed_iterations"] == journal["completed_iterations"] == 3
    assert summary["total_proposals"] == summary["evaluations"] == 6
    assert summary["early_stopping_triggered"] is True
    assert summary["stop_reason"] == "fitness_no_improvement"
    assert summary["early_stopping_state"]["patience_counter"] == 2
    assert summary["early_stopping_state"]["global_best_fitness"] is not None
    assert summary["early_stopping_state"]["metric"] == "fitness"
    assert 0 <= len(trained) - trained_before_resume <= 2
    assert summary["configured_population_size"] == 2
    assert summary["configured_max_iterations"] == 8
    assert summary["total_runtime"] == summary["total_runtime_seconds"]
    assert summary["average_candidate_epochs"] == 1
    assert summary["average_candidate_evaluation_seconds"] > 0
    assert summary["estimated_runtime_at_max_iterations_seconds"] >= summary["total_runtime"]


def test_nsga_run_stops_on_fixed_reference_hypervolume_and_keeps_archive(
        tmp_path, monkeypatch):
    import nas.experiment as module
    import nas.training as training

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(
        algorithm="nsga2", population=2, initial_population=2, iterations=8,
        budget=16, measure_latency=False,
        early_stopping={"enabled": True, "min_iterations": 2,
                        "patience": 2, "min_delta": .001})
    config["search_space"] = {
        "stem": ["light"], "stage1": ["residual"], "stage2": ["residual"],
        "stage3": ["residual"], "stage4": ["residual"],
    }
    config["training"]["epochs"] = 1
    monkeypatch.setattr(
        training, "run_epoch",
        lambda *_args, **_kwargs: {
            "loss": 1.0, "macro_f1": .5, "accuracy": .5,
            "balanced_accuracy": .5, "precision_macro": .5,
            "recall_macro": .5, "confusion_matrix": [[1, 1], [1, 1]],
        })
    experiment = run_search(config, tmp_path)
    summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))
    journal = json.loads((experiment / "search_checkpoint.json").read_text(encoding="utf-8"))
    assert summary["completed_iterations"] == 3
    assert summary["total_proposals"] == 6
    assert summary["early_stopping_triggered"] is True
    assert summary["stop_reason"] == "hypervolume_no_improvement"
    assert summary["best_hypervolume"] == pytest.approx(
        journal["early_stopping_state"]["best_hypervolume"])
    assert summary["hypervolume_reference_point"] == [1, 1, 1, 1]
    assert summary["pareto_archive"]
    assert journal["generations"][-1]["archive"] == summary["pareto_archive"]


def test_terminal_nas_stop_is_not_replayed_as_new_iterations_after_restart(
        tmp_path, monkeypatch):
    import nas.experiment as module
    import nas.training as training

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(
        algorithm="evolution", population=2, initial_population=2, iterations=8,
        budget=16, measure_latency=False,
        early_stopping={"enabled": True, "min_iterations": 2,
                        "patience": 1, "min_delta": .001})
    config["search_space"] = {
        "stem": ["light"], "stage1": ["residual"], "stage2": ["residual"],
        "stage3": ["residual"], "stage4": ["residual"],
    }
    config["training"]["epochs"] = 1
    real_train = module.train
    real_search = module.evolution.search
    trained = []
    interrupt = [True]

    def fake_epoch(*_args, **_kwargs):
        return {
            "loss": 1.0, "macro_f1": .5, "accuracy": .5,
            "balanced_accuracy": .5, "precision_macro": .5,
            "recall_macro": .5, "confusion_matrix": [[1, 1], [1, 1]],
        }

    def counted_train(*args, **kwargs):
        trained.append(1)
        return real_train(*args, **kwargs)

    def interrupt_after_terminal_callback(evaluator, **kwargs):
        callback = kwargs["on_generation"]

        def interrupting_callback(generation, *args):
            should_stop = callback(generation, *args)
            if should_stop and interrupt[0]:
                interrupt[0] = False
                raise KeyboardInterrupt
            return should_stop

        kwargs["on_generation"] = interrupting_callback
        return real_search(evaluator, **kwargs)

    monkeypatch.setattr(training, "run_epoch", fake_epoch)
    monkeypatch.setattr(module, "train", counted_train)
    monkeypatch.setattr(module.evolution, "search", interrupt_after_terminal_callback)
    with pytest.raises(KeyboardInterrupt):
        run_search(config, tmp_path)
    experiment = next(tmp_path.glob("study_*/experiment_*"))
    trained_at_stop = len(trained)
    journal = json.loads((experiment / "search_checkpoint.json").read_text(encoding="utf-8"))
    assert journal["early_stopping_state"]["early_stopping_stop_reason"] == (
        "fitness_no_improvement")
    assert journal["completed_iterations"] == 2

    def forbidden_search(*_args, **_kwargs):
        raise AssertionError("A terminal early-stop checkpoint must not run more iterations")

    monkeypatch.setattr(module.evolution, "search", forbidden_search)
    resumed_config = yaml.safe_load(yaml.safe_dump(config))
    resumed_config["checkpoint"] = {"mode": "resume", "experiment_path": str(experiment)}
    run_search(resumed_config, tmp_path, resume_path=experiment)
    summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))
    assert summary["completed_iterations"] == 2
    assert summary["total_proposals"] == 4
    assert summary["stop_reason"] == "fitness_no_improvement"
    assert len(trained) == trained_at_stop


def test_search_reports_epochs_without_validation(tmp_path, monkeypatch):
    import csv
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            latency_warmup=0, latency_repeats=1, measure_latency=False, seed=19)
    config["training"].update(epochs=2, validation_frequency=2)
    config["training"]["seed"] = 73
    genome = Genome.decode([0] * 5)
    monkeypatch.setattr(module.evolution, "search", lambda evaluator, **kwargs: evaluator(genome))
    experiment = run_search(config, tmp_path)
    run = next(experiment.glob("run_*"))
    history = json.loads((run / "history.json").read_text())
    state = json.loads((experiment / "experiment.json").read_text())
    assert state["training_seed"] == 73 and state["search_seed"] == 19
    assert json.loads((run / "metrics.json").read_text())["latency"] is None
    assert history[0]["validation"] is None and history[1]["validation"] is not None
    with (run / "history.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["validation_loss"] == "" and rows[1]["validation_loss"] != ""
    assert (run / "training_curves.png").is_file()


def test_explicit_experiment_and_run_identifiers(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["experiment"] = {"study_id": "trial", "experiment_id": "first", "run_id": "candidate",
                            "name": "Test", "description": "Small wiring test"}
    config["checkpoint"] = {"retention": 4}
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            latency_warmup=0, latency_repeats=1, latency_batch_size=2)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    experiment = run_search(config, tmp_path)
    assert experiment.name == "experiment_first" and experiment.parent.name == "study_trial"
    assert (experiment / "run_candidate_000001" / "checkpoint.pt").is_file()
    metrics = json.loads((experiment / "run_candidate_000001" / "metrics.json").read_text())
    assert metrics["latency"]["input_shape"] == [2, 3, 224, 224]
    assert len(list(experiment.glob("search_checkpoint.json.snapshot-*"))) == 1
    state = json.loads((experiment / "experiment.json").read_text())
    assert state["name"] == "Test" and state["description"] == "Small wiring test"
    with pytest.raises(FileExistsError):
        run_search(config, tmp_path)


def test_invalid_device_is_rejected_before_study_creation(tmp_path):
    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["device"] = "meta"
    with pytest.raises(ValueError, match="CPU and CUDA"):
        run_search(config, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_restart_creates_new_experiment_without_overwriting(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1,
                            latency_warmup=0, latency_repeats=1)
    config["experiment"] = {"study_id": "original", "experiment_id": "first"}
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    original = run_search(config, tmp_path)
    before = (original / "experiment.json").read_bytes()
    restart_config = {**config, "checkpoint": {"mode": "restart", "experiment_path": str(original)}}
    restarted = run_search(restart_config, tmp_path)
    assert restarted != original and restarted.parent != original.parent
    assert (original / "experiment.json").read_bytes() == before
    state = json.loads((restarted / "experiment.json").read_text())
    assert state["restart_of"] == str(original.resolve())
    assert json.loads((restarted / "summary.json").read_text())["cache_hits"] == 1


def test_resume_before_first_checkpoint_initializes_safely(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    study = tmp_path / "study_interrupted"
    experiment = study / "experiment_interrupted"
    experiment.mkdir(parents=True)
    (study / "study.json").write_text(json.dumps({"id": study.name, "status": "running"}))
    (experiment / "experiment.json").write_text(json.dumps(
        {"id": experiment.name, "study_id": study.name, "status": "running", "algorithm": "evolution",
         "search_space_version": SEARCH_SPACE_VERSION, "flops_model_version": "3"}))
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    assert run_search(config, tmp_path, resume_path=experiment) == experiment.resolve()
    assert json.loads((experiment / "experiment.json").read_text())["status"] == "completed"
    assert (experiment / "search_checkpoint.json").is_file()


def test_resume_preserves_time_recorded_at_epoch_after_abrupt_interruption(tmp_path, monkeypatch):
    import nas.experiment as module

    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["search"].update(algorithm="evolution", population=1, iterations=1, measure_latency=False)
    monkeypatch.setattr(module.evolution, "search",
                        lambda evaluator, **kwargs: evaluator(Genome.decode([0] * 5)))
    real_write = module.write_json
    interrupted = []

    def interrupt_after_epoch(path, data):
        real_write(path, data)
        if (Path(path).name == "search_checkpoint.json" and data.get("pending")
                and list((tmp_path / ".evaluation_cache" / "recovery").glob("*.pt"))
                and not interrupted):
            interrupted.append(True)
            raise KeyboardInterrupt()

    monkeypatch.setattr(module, "write_json", interrupt_after_epoch)
    with pytest.raises(KeyboardInterrupt):
        run_search(config, tmp_path)
    experiment = next(tmp_path.glob("study_*/experiment_*"))
    assert json.loads((experiment / "experiment.json").read_text())["status"] == "interrupted"
    assert json.loads((experiment.parent / "study.json").read_text())["status"] == "interrupted"
    run = next(experiment.glob("run_*"))
    assert json.loads((run / "run.json").read_text())["status"] == "interrupted"
    cache_entry = next((tmp_path / ".evaluation_cache" / "entries").glob("*.json"))
    assert json.loads(cache_entry.read_text())["status"] == "interrupted"
    journal = json.loads((experiment / "search_checkpoint.json").read_text())
    elapsed = journal["elapsed_seconds"]
    assert elapsed > 0
    run_search(config, tmp_path, resume_path=experiment)
    state = json.loads((experiment / "experiment.json").read_text())
    assert state["duration_seconds"] >= elapsed
