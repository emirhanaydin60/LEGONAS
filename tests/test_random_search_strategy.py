import inspect
import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import experiment_runner
import random_search_strategy
from nas.optimization import nsga2
from nas.optimization.fitness import objectives


def metrics(genome):
    value = sum(genome.encode())
    return {
        "macro_f1": value / 5,
        "loss": value,
        "parameters": 100 + value,
        "flops": 200 + value,
    }


def test_search_signature_matches_nsga2():
    assert inspect.signature(random_search_strategy.uniform_random_search) == inspect.signature(
        nsga2.search)


def test_search_is_deterministic_for_fixed_seed():
    first = random_search_strategy.uniform_random_search(metrics, seed=13)
    second = random_search_strategy.uniform_random_search(metrics, seed=13)
    assert first == second


def test_search_obeys_proposal_budget():
    history = random_search_strategy.uniform_random_search(
        metrics, population=8, iterations=16, budget=128, seed=13)
    assert len(history) == 128


def test_search_does_not_use_crossover(monkeypatch):
    original_default_rng = random_search_strategy.np.random.default_rng
    calls = 0

    class NoCrossoverRng:
        def __init__(self, rng):
            self.rng = rng

        @property
        def bit_generator(self):
            return self.rng.bit_generator

        def integers(self, *args, **kwargs):
            return self.rng.integers(*args, **kwargs)

        def random(self, *_args, **_kwargs):
            raise AssertionError("Random search must not use crossover or mutation")

    def tracked_default_rng(seed):
        nonlocal calls
        calls += 1
        rng = original_default_rng(seed)
        return NoCrossoverRng(rng) if calls == 1 else rng

    monkeypatch.setattr(
        random_search_strategy.np.random, "default_rng", tracked_default_rng)
    random_search_strategy.uniform_random_search(
        metrics, population=4, iterations=3, seed=13)


def test_interrupted_search_resumes_to_identical_history():
    saved = {}
    evaluated = []

    def evaluator(genome):
        result = metrics(genome)
        evaluated.append(random_search_strategy.nsga2.MultiEvaluation(
            genome, objectives(result)))
        return result

    def checkpoint(generation, population, archive, rng):
        if generation == 2:
            saved.update(
                completed_iterations=generation,
                history=list(evaluated),
                population=list(population),
                archive=list(archive),
                rng=rng)
            return True
        return False

    expected = random_search_strategy.uniform_random_search(
        metrics, population=4, iterations=5, budget=20, seed=17)
    random_search_strategy.uniform_random_search(
        evaluator, population=4, iterations=5, budget=20, seed=17,
        on_generation=checkpoint)
    resumed = random_search_strategy.uniform_random_search(
        metrics, population=4, iterations=5, budget=20, seed=17,
        resume_state=saved)
    assert resumed == expected


def test_generation_one_matches_nsga2_for_same_seed():
    random_history = random_search_strategy.uniform_random_search(
        metrics, population=4, iterations=1, seed=29)
    nsga_history = nsga2.search(metrics, population=4, iterations=1, seed=29)
    assert random_history == nsga_history


def test_install_restore_and_context_manager():
    original = nsga2.search
    restore = random_search_strategy.install()
    assert nsga2.search is random_search_strategy.uniform_random_search
    restore()
    assert nsga2.search is original

    with random_search_strategy.installed():
        assert nsga2.search is random_search_strategy.uniform_random_search
    assert nsga2.search is original


def test_runner_rejects_unknown_search_strategy(tmp_path):
    config = tmp_path / "smoke.yaml"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown search strategy"):
        experiment_runner.run_experiment(
            config, tmp_path / "output", "nsga2", 0, search_strategy="unknown")
    with pytest.raises(SystemExit):
        experiment_runner.build_parser().parse_args([
            "--config", "config.yaml", "--output-dir", "output",
            "--algorithm", "nsga2", "--seed", "0",
            "--search-strategy", "unknown",
        ])


def test_runner_rejects_uniform_search_for_non_nsga2_config(tmp_path, monkeypatch):
    config_path = PROJECT_ROOT / "configs" / "smoke.yaml"
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(seed=11, device="cpu")
    config["search"].update(
        algorithm="evolution", seed=11, population=1, initial_population=1,
        iterations=1, budget=1, measure_latency=False, latency_warmup=0,
        latency_repeats=1,
        early_stopping={"enabled": False, "min_iterations": 1,
                        "patience": 2, "min_delta": .001})
    config["training"].update(seed=11)
    config["search_space"] = {
        "stem": ["light"], "stage1": ["residual"], "stage2": ["residual"],
        "stage3": ["residual"], "stage4": ["residual"],
    }
    config["cache"] = {"enabled": False, "validate": True}
    config["fitness"]["mode"] = "weighted"
    path = tmp_path / "synthetic.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(experiment_runner, "_setup_logging", lambda _path: None)
    assert experiment_runner.run_experiment(
        path, tmp_path / "output", "evolution", 11,
        search_strategy="uniform_random") == 1
    status = json.loads(
        (tmp_path / "output" / "experiment_status.json").read_text(encoding="utf-8"))
    assert "only supported with the nsga2 algorithm" in status["error_details"]
