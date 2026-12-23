import pytest

from nas.optimization import evolution, nsga2
from nas.optimization.early_stopping import advance_state, initial_state
from nas.optimization.pareto import front_quality, hypervolume


REFERENCE = (1.0, 1.0, 1.0, 1.0)
BOUNDS = {
    "macro_f1": [0.0, 1.0],
    "loss": [0.0, 10.0],
    "parameters": [0.0, 10_000_000.0],
    "flops": [0.0, 2_000_000_000.0],
}


def _settings(**overrides):
    return {
        "enabled": True,
        "min_iterations": 1,
        "patience": 6,
        "min_delta": 0.001,
        "max_iterations": 50,
        "population_size": 2,
        **overrides,
    }


def _evolution_run(values, *, iterations, settings):
    observed = []
    generation_states = []
    settings = {**settings, "max_iterations": iterations}
    state = initial_state(settings, "evolution", REFERENCE)

    def evaluate(_genome):
        value = values[len(observed)]
        observed.append(value)
        return value

    def on_generation(generation, _population, _rng):
        nonlocal state
        state = advance_state(
            state, generation, macro_f1=.5, fitness=min(observed), hypervolume=None,
            outside_reference_count=0, proposal_budget_reached=False)
        generation_states.append(dict(state))
        return state["early_stopping_stop_reason"] is not None

    history = evolution.search(
        evaluate, population=2, initial_population=2, iterations=iterations,
        budget=2 + 2 * (iterations - 1), seed=3, on_generation=on_generation)
    return history, generation_states


def test_evolution_continuous_fitness_improvement_runs_full_budget():
    history, states = _evolution_run(
        [.50, .40, .49, .30, .48, .20, .47, .10],
        iterations=4, settings=_settings(min_iterations=2, patience=2))
    assert len(history) == 8
    assert len(states) == 4
    assert states[-1]["early_stopping_stop_reason"] == "maximum_iterations"
    assert states[-1]["patience_counter"] == 0


def test_evolution_stops_after_six_stale_iterations():
    history, states = _evolution_run(
        [.5] * 40, iterations=20, settings=_settings())
    assert [state["completed_iterations"] for state in states] == list(range(1, 8))
    assert states[-1]["patience_counter"] == 6
    assert states[-1]["early_stopping_stop_reason"] == "fitness_no_improvement"
    assert states[-1]["global_best_fitness"] == pytest.approx(.5)
    assert len(history) == 14


def test_evolution_minimum_iteration_guard_and_min_delta():
    history, states = _evolution_run(
        [.5, .4, .3995, .5, .399, .5],
        iterations=6, settings=_settings(min_iterations=3, patience=2))
    assert [state["completed_iterations"] for state in states] == [1, 2, 3]
    assert states[-1]["patience_counter"] == 2
    assert states[-1]["early_stopping_stop_reason"] == "fitness_no_improvement"
    assert states[-1]["global_best_fitness"] == pytest.approx(.399)
    assert len(history) == 6


def test_evolution_patience_resets_on_significant_improvement():
    history, states = _evolution_run(
        [.5, .4, .5, .3, .2995, .5, .28, .5, .2795, .5, .279, .5],
        iterations=8, settings=_settings(patience=2))
    assert states[1]["patience_counter"] == 0
    assert states[2]["patience_counter"] == 1
    assert states[3]["patience_counter"] == 0
    assert states[-1]["completed_iterations"] == 6
    assert states[-1]["early_stopping_stop_reason"] == "fitness_no_improvement"
    assert len(history) == 12


def test_evolution_disabled_early_stopping_runs_maximum_400_proposals():
    values = [.5] * 400
    seen = []
    settings = _settings(enabled=False, max_iterations=50, population_size=8)
    state = initial_state(settings, "evolution", REFERENCE)

    def evaluate(_genome):
        seen.append(1)
        return values[len(seen) - 1]

    generations = []

    def on_generation(iteration, *_args):
        nonlocal state
        state = advance_state(
            state, iteration, macro_f1=.5, fitness=.5, hypervolume=None,
            outside_reference_count=0, proposal_budget_reached=False)
        generations.append(iteration)
        return state["early_stopping_stop_reason"] is not None

    history = evolution.search(
        evaluate, population=8, initial_population=8, iterations=50,
        budget=400, seed=2, on_generation=on_generation)
    assert len(history) == len(seen) == 400
    assert generations == list(range(1, 51))
    assert state["early_stopping_enabled"] is False
    assert state["early_stopping_stop_reason"] == "maximum_iterations"


def test_hypervolume_known_four_dimensional_example_and_duplicate_points():
    point = (.5, .5, .5, .5)
    assert hypervolume([point], REFERENCE) == pytest.approx(.0625)
    assert hypervolume([point, point], REFERENCE) == pytest.approx(.0625)


def test_front_quality_deduplicates_points_and_reports_outside_reference():
    metrics = (.5, 5.0, 5_000_000.0, 1_000_000_000.0)
    vectors = [(-metrics[0], *metrics[1:]), (-metrics[0], *metrics[1:]),
               (-.6, 20.0, 5_000_000.0, 1_000_000_000.0)]
    quality = front_quality(vectors, BOUNDS, REFERENCE)
    assert quality["unique_objective_points"] == 2
    assert quality["hypervolume"] == pytest.approx(.5 ** 4)
    assert quality["outside_reference_count"] == 1
    assert quality["normalized_reference"] == list(REFERENCE)


def test_nsga_patience_tracks_best_hypervolume_not_archive_size():
    state = initial_state(_settings(min_iterations=2, patience=2), "nsga2", REFERENCE)
    sequence = [(.2, 0), (.3, 0), (.3, 0), (.3, 0)]
    states = []
    for iteration, (hv, outside) in enumerate(sequence, start=1):
        state = advance_state(
            state, iteration, macro_f1=.7, hypervolume=hv,
            outside_reference_count=outside, proposal_budget_reached=False)
        states.append(state)
    assert states[1]["patience_counter"] == 0
    assert states[2]["patience_counter"] == 1
    assert states[3]["patience_counter"] == 2
    assert states[3]["best_hypervolume"] == pytest.approx(.3)
    assert states[3]["early_stopping_stop_reason"] == "hypervolume_no_improvement"


def test_nsga_improvement_resets_patience_and_minimum_iteration_applies():
    state = initial_state(_settings(min_iterations=4, patience=2), "nsga2", REFERENCE)
    values = [.2, .2, .2, .25, .25, .25]
    states = []
    for iteration, hv in enumerate(values, start=1):
        state = advance_state(
            state, iteration, macro_f1=.8, hypervolume=hv,
            outside_reference_count=0, proposal_budget_reached=False)
        states.append(state)
    assert states[2]["patience_counter"] == 2
    assert states[2]["early_stopping_stop_reason"] is None
    assert states[3]["patience_counter"] == 0
    assert states[5]["completed_iterations"] == 6
    assert states[5]["early_stopping_stop_reason"] == "hypervolume_no_improvement"


def test_nsga_sub_delta_hypervolume_changes_do_not_reset_patience():
    state = initial_state(_settings(min_iterations=1, patience=2), "nsga2", REFERENCE)
    for iteration, hv in enumerate((.2, .2005, .201), start=1):
        state = advance_state(
            state, iteration, macro_f1=.8, hypervolume=hv,
            outside_reference_count=0, proposal_budget_reached=False)
    assert state["best_hypervolume"] == pytest.approx(.201)
    assert state["patience_counter"] == 2
    assert state["early_stopping_stop_reason"] == "hypervolume_no_improvement"


def test_nsga_actual_search_stop_preserves_last_pareto_archive():
    archives = []

    def evaluator(genome):
        encoded = genome.encode()
        return {
            "macro_f1": .5 + .4 * encoded[0],
            "loss": 1.0 + encoded[1],
            "parameters": 1000 + 1000 * encoded[2],
            "flops": 2000 + 1000 * encoded[3],
        }

    def on_generation(generation, _population, archive, _rng):
        archives.append((generation, list(archive)))
        return generation == 3

    history = nsga2.search(
        evaluator, population=4, initial_population=4, iterations=10,
        budget=40, seed=19, on_generation=on_generation)
    assert len(archives) == 3
    assert len(history) == 12
    assert archives[-1][0] == 3
    assert archives[-1][1]
    assert archives[-1][1] == nsga2.update_archive([], history, 100)
