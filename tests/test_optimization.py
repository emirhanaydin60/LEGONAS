import math

import pytest

from nas.optimization import evolution, gwo, pso, random_search, nsga2
from nas.optimization.fitness import (
    EVOLUTION_WEIGHTS, evolution_fitness_components, evolution_fitness_protocol,
    weighted_fitness, objectives, dominates, pareto_indices,
)
from nas.search_space import Genome, resolve_choices, validate_genome


def score(genome):
    return sum(genome.encode())


@pytest.mark.parametrize("algorithm", [random_search, gwo, pso])
def test_search_reproducibility_and_budget(algorithm):
    history = algorithm.search(score, population=4, iterations=3, seed=11)
    assert len(history) == 12
    assert history == algorithm.search(score, population=4, iterations=3, seed=11)
    assert all(0 <= v <= 1 for result in history for v in result.genome.encode())


def test_fitness_and_pareto():
    metrics = dict(macro_f1=.8, loss=.5, parameters=50, flops=100)
    bounds = dict(macro_f1=[0, 1], loss=[0, 1], parameters=[0, 100], flops=[0, 200])
    assert weighted_fitness(metrics, bounds) == pytest.approx(.38)
    assert objectives(metrics) == (-.8, .5, 50, 100)
    assert dominates((1, 2), (2, 2))
    assert not dominates((1, 2), (2, 1))
    assert pareto_indices([(1, 2), (2, 1), (2, 2)]) == [0, 1]
    with pytest.raises(ValueError):
        weighted_fitness(metrics, bounds, {k: 1 for k in bounds})
    with pytest.raises(ValueError):
        dominates((float("nan"),), (0,))


def test_evolution_fitness_uses_fixed_references_and_records_components():
    metrics = dict(macro_f1=.8, loss=.5, parameters=5_000_000, flops=1_000_000_000)
    bounds = dict(macro_f1=[0, 1], loss=[0, 10],
                  parameters=[0, 10_000_000], flops=[0, 2_000_000_000])
    result = evolution_fitness_components(metrics, bounds)
    normalized = result["normalized_components"]
    weighted = result["weighted_components"]
    assert EVOLUTION_WEIGHTS == {
        "macro_f1": .45, "loss": .35, "parameters": .1, "flops": .1,
    }
    assert sum(EVOLUTION_WEIGHTS.values()) == pytest.approx(1.0)
    assert normalized == pytest.approx({
        "macro_f1": .2, "loss": .5 / math.log(10),
        "parameters": .5, "flops": .5,
    })
    assert weighted == pytest.approx({
        "macro_f1": .09, "loss": .35 * .5 / math.log(10),
        "parameters": .05, "flops": .05,
    })
    assert result["total"] == pytest.approx(sum(weighted.values()))
    assert result["references"] == {
        "loss_denominator": math.log(10),
        "parameters": 10_000_000, "flops": 2_000_000_000,
    }
    protocol = evolution_fitness_protocol(bounds)
    assert protocol["direction"] == "minimize"
    assert "parameters/parameter_reference" in protocol["formula"]
    assert protocol["references"]["parameters"] == 10_000_000
    with pytest.raises(ValueError, match="exceeds"):
        evolution_fitness_components({**metrics, "parameters": 10_000_001}, bounds)
    with pytest.raises(ValueError, match="finite"):
        evolution_fitness_components({**metrics, "loss": float("inf")}, bounds)


def test_nsga_ii_keeps_four_unweighted_objectives():
    metrics = {"macro_f1": .8, "loss": .5, "parameters": 50, "flops": 100}
    result = nsga2.search(lambda _genome: metrics, population=2,
                          initial_population=2, iterations=1, seed=7)
    assert all(item.objectives == (-.8, .5, 50.0, 100.0) for item in result)


def test_nsga2_budget_and_determinism():
    def metrics(genome):
        value = score(genome)
        return dict(macro_f1=value / 5, loss=value, parameters=100, flops=200)

    result = nsga2.search(metrics, population=4, iterations=3, seed=7)
    assert len(result) == 12
    assert result == nsga2.search(metrics, population=4, iterations=3, seed=7)
    assert nsga2.fronts(result)


def test_aging_evolution_budget_mutations_and_reproducibility():
    history = evolution.search(score, population=4, iterations=3, seed=11)
    assert len(history) == 12
    assert history == evolution.search(score, population=4, iterations=3, seed=11)
    for index in range(4, len(history)):
        previous = history[max(0, index - 4):index]
        assert any(sum(a != b for a, b in zip(item.genome.values(),
                                              history[index].genome.values())) == 1
                   for item in previous)
    with pytest.raises(ValueError, match="tournament_size"):
        evolution.search(score, tournament_size=0)


def test_evolution_resume_starts_after_saved_generation_without_re_evaluating_history():
    from nas.optimization.common import Evaluation

    all_scores = []
    saved = {}

    def objective(genome):
        value = sum(genome.encode())
        all_scores.append((genome, value))
        return value

    def checkpoint(generation, population, rng):
        if generation == 2:
            saved.update(
                completed_iterations=generation,
                history=[Evaluation(genome, value) for genome, value in all_scores],
                population=list(population), rng=rng)

    full = evolution.search(objective, population=4, initial_population=4,
                            iterations=5, budget=20, seed=17,
                            on_generation=checkpoint)
    prior_calls = len(all_scores)
    resumed_calls = []
    generations = []
    resumed = evolution.search(
        lambda genome: resumed_calls.append(genome) or sum(genome.encode()),
        population=4, initial_population=4, iterations=5, budget=20, seed=17,
        resume_state=saved,
        on_generation=lambda generation, *_: generations.append(generation))
    assert resumed == full
    assert len(resumed_calls) == 12
    assert generations == [3, 4, 5]
    assert prior_calls == 20


def test_nsga2_resume_starts_after_saved_generation_and_preserves_archive():
    saved = {}
    all_evaluations = []

    def metrics(genome):
        values = genome.encode()
        result = {
            "macro_f1": sum(values) / 5,
            "loss": sum(value * value for value in values),
            "parameters": 100 + sum(values) * 100,
            "flops": 200 + sum(value * value for value in values) * 100,
        }
        all_evaluations.append((genome, objectives(result)))
        return result

    def checkpoint(generation, population, archive, rng):
        if generation == 2:
            saved.update(
                completed_iterations=generation,
                history=[nsga2.MultiEvaluation(genome, vector)
                         for genome, vector in all_evaluations],
                population=list(population), archive=list(archive), rng=rng)

    full = nsga2.search(metrics, population=4, initial_population=4,
                        iterations=5, budget=20, seed=23,
                        on_generation=checkpoint)
    resumed_evaluations = []
    generations = []
    resumed = nsga2.search(
        lambda genome: resumed_evaluations.append(genome) or {
            "macro_f1": sum(genome.encode()) / 5,
            "loss": sum(value * value for value in genome.encode()),
            "parameters": 100 + sum(genome.encode()) * 100,
            "flops": 200 + sum(value * value for value in genome.encode()) * 100,
        },
        population=4, initial_population=4, iterations=5, budget=20, seed=23,
        resume_state=saved,
        on_generation=lambda generation, *_: generations.append(generation))
    assert resumed == full
    assert len(resumed_evaluations) == 12
    assert generations == [3, 4, 5]
    assert saved["archive"] == nsga2.update_archive([], full[:8], 100)


@pytest.mark.parametrize("algorithm", ["evolution", "nsga2"])
def test_search_respects_configured_categorical_subsets(algorithm):
    space = {"stem": ["light"], "stage1": ["mbconv", "residual"],
             "stage2": ["regnet"], "stage3": ["dense"], "stage4": ["separable"]}
    choices = resolve_choices(space)

    def configured_score(genome):
        return sum(options.index(value) / len(options)
                   for value, options in zip(genome.values(), choices))

    def metrics(genome):
        return dict(macro_f1=.5, loss=1, parameters=100, flops=200)

    if algorithm == "evolution":
        results = evolution.search(configured_score, population=4, iterations=3,
                                   seed=8, choices=choices)
    else:
        results = nsga2.search(metrics, population=4, iterations=3, seed=8, choices=choices,
                               crossover_probability=.5, mutation_probability=1)
    assert len(results) == 12
    assert all(all(value in options for value, options in zip(item.genome.values(), choices))
               for item in results)
    with pytest.raises(ValueError, match="stage1"):
        resolve_choices({**space, "stage1": ["unknown"]})
    with pytest.raises(ValueError, match="stage1"):
        resolve_choices({**space, "stage1": ["mbconv", "mbconv"]})


def test_search_space_structured_entries_allow_registered_blocks_at_every_stage():
    from nas.search_space import Genome
    space = {"stem": {"enabled": False, "fixed": "resnet"},
             "stage_1": {"enabled": True, "candidates": ["dense"]},
             "stage_2": {"enabled": True, "candidates": ["dense"]},
             "stage_3": {"enabled": True, "candidates": ["separable"]},
             "stage_4": {"enabled": True, "candidates": ["mbconv"]}}
    choices = resolve_choices(space)
    genome = Genome.decode([0] * 5, choices)
    assert genome.values() == ("resnet", "dense", "dense", "separable", "mbconv")
    assert Genome.decode(genome.encode(choices), choices) == genome
    assert validate_genome(genome, choices) == genome
    with pytest.raises(ValueError, match="fixed"):
        resolve_choices({**space, "stage_1": {"enabled": False, "candidates": ["dense"]}})


@pytest.mark.parametrize("algorithm", [evolution, nsga2])
def test_optimizer_only_evaluates_explicit_active_choices(algorithm):
    choices = resolve_choices({
        "stem": ["light"], "stage1": ["residual"], "stage2": ["mbconv"],
        "stage3": ["convnext"], "stage4": ["regnet"],
    })
    seen = []
    if algorithm is evolution:
        result = algorithm.search(lambda genome: seen.append(genome) or 0.0,
                                  population=1, iterations=1, choices=choices)
    else:
        result = algorithm.search(
            lambda genome: seen.append(genome) or
            {"macro_f1": .5, "loss": 1, "parameters": 100, "flops": 200},
            population=2, iterations=1, choices=choices)
    assert len(result) == len(seen)
    assert all(validate_genome(genome, choices) for genome in seen)


def test_nsga2_archive_deduplicates_and_is_bounded():
    from nas.search_space import Genome
    genomes = [Genome.decode([value] * 5) for value in (0, .4, .9)]
    items = [nsga2.MultiEvaluation(genomes[0], (0., 2., 2., 2.)),
             nsga2.MultiEvaluation(genomes[1], (1., 1., 1., 1.)),
             nsga2.MultiEvaluation(genomes[2], (2., 3., 3., 3.))]
    assert nsga2.update_archive([], items + [items[0]], 10) == items[:2]
    assert len(nsga2.update_archive([], items, 1)) == 1
    conflict = nsga2.MultiEvaluation(genomes[0], (0., 0., 0., 0.))
    with pytest.raises(ValueError, match="inconsistent"):
        nsga2.update_archive([items[0]], [conflict], 10)


@pytest.mark.parametrize("algorithm", ["evolution", "nsga2"])
def test_partial_budget_and_unique_proposals(algorithm):
    generations = []

    def metrics(genome):
        value = score(genome)
        return dict(macro_f1=value / 5, loss=value, parameters=100, flops=200)

    options = dict(population=4, initial_population=3, iterations=4, budget=9,
                   seed=9, duplicate_policy="resample",
                   on_generation=lambda generation, *args: generations.append(generation))
    if algorithm == "evolution":
        results = evolution.search(score, mutation_probability=0, **options)
    else:
        results = nsga2.search(metrics, mutation_probability=0, crossover_probability=0, **options)
    assert len(results) == 9
    assert len({item.genome for item in results}) == 9
    assert generations == [1, 2, 3]
    with pytest.raises(ValueError, match="budget"):
        if algorithm == "evolution":
            evolution.search(score, population=4, iterations=2, budget=10)
        else:
            nsga2.search(metrics, population=4, iterations=2, budget=10)


@pytest.mark.parametrize("algorithm", ["evolution", "nsga2"])
def test_unique_budget_rejects_search_space_exhaustion(algorithm):
    choices = tuple((option[0],) for option in resolve_choices())
    with pytest.raises(ValueError, match="exceeds the search space"):
        if algorithm == "evolution":
            evolution.search(score, population=2, iterations=1, choices=choices, duplicate_policy="resample")
        else:
            nsga2.search(lambda g: dict(macro_f1=.5, loss=1, parameters=1, flops=1),
                         population=2, iterations=1, choices=choices, duplicate_policy="resample")
