"""NAS-iteration early stopping state transitions."""

import math


def initial_state(settings, algorithm, hypervolume_reference_point):
    if algorithm in ("evolution", "regularized_evolution"):
        metric = "fitness"
    elif algorithm == "nsga2":
        metric = "hypervolume"
    else:
        raise ValueError(f"NAS early stopping is unsupported for {algorithm}")
    return {
        "metric": metric,
        "configured_max_iterations": settings["max_iterations"],
        "configured_population_size": settings["population_size"],
        "early_stopping_enabled": settings["enabled"],
        "min_iterations": settings["min_iterations"],
        "patience": settings["patience"],
        "min_delta": settings["min_delta"],
        "hypervolume_reference_point": list(hypervolume_reference_point),
        "completed_iterations": 0,
        "global_best_macro_f1": None,
        "global_best_fitness": None,
        "best_hypervolume": None,
        "current_hypervolume": None,
        "hypervolume_outside_reference_count": 0,
        "patience_counter": 0,
        "early_stopping_stop_reason": None,
    }


def advance_state(state, iteration, *, macro_f1=None, fitness=None, hypervolume=None,
                  outside_reference_count, proposal_budget_reached):
    if iteration != state["completed_iterations"] + 1:
        raise ValueError("NAS early-stopping iterations must be completed in order")
    if isinstance(outside_reference_count, bool) or not isinstance(outside_reference_count, int) \
            or outside_reference_count < 0:
        raise ValueError("outside_reference_count must be a nonnegative integer")
    next_state = dict(state)
    next_state["completed_iterations"] = iteration
    next_state["hypervolume_outside_reference_count"] = outside_reference_count

    if macro_f1 is not None:
        macro_f1 = float(macro_f1)
        if not math.isfinite(macro_f1) or not 0 <= macro_f1 <= 1:
            raise ValueError("global best validation Macro-F1 must be in [0, 1]")
        previous = state["global_best_macro_f1"]
        next_state["global_best_macro_f1"] = (
            macro_f1 if previous is None else max(previous, macro_f1))

    fitness_improved = False
    if fitness is not None:
        fitness = float(fitness)
        if not math.isfinite(fitness) or fitness < 0:
            raise ValueError("global best Evolution fitness must be finite and nonnegative")
        previous = state["global_best_fitness"]
        fitness_improved = previous is None or fitness < previous - state["min_delta"]
        next_state["global_best_fitness"] = (
            fitness if previous is None else min(previous, fitness))

    hypervolume_improved = False
    if hypervolume is not None:
        hypervolume = float(hypervolume)
        if not math.isfinite(hypervolume) or hypervolume < 0:
            raise ValueError("best hypervolume must be finite and nonnegative")
        previous = state["best_hypervolume"]
        hypervolume_improved = previous is None or hypervolume > previous + state["min_delta"]
        next_state["current_hypervolume"] = hypervolume
        next_state["best_hypervolume"] = (
            hypervolume if previous is None else max(previous, hypervolume))

    if state["metric"] == "fitness" and fitness is None:
        raise ValueError("Evolution early stopping requires a fitness value")
    if state["metric"] == "hypervolume" and hypervolume is None:
        raise ValueError("NSGA-II early stopping requires a hypervolume value")
    improved = (fitness_improved if state["metric"] == "fitness"
                else hypervolume_improved)
    if state["early_stopping_enabled"]:
        next_state["patience_counter"] = 0 if improved else state["patience_counter"] + 1
        if (iteration >= state["min_iterations"]
                and next_state["patience_counter"] >= state["patience"]):
            next_state["early_stopping_stop_reason"] = (
                "fitness_no_improvement" if state["metric"] == "fitness"
                else "hypervolume_no_improvement")
    else:
        next_state["patience_counter"] = 0

    if (next_state["early_stopping_stop_reason"] is None
            and iteration >= state["configured_max_iterations"]):
        next_state["early_stopping_stop_reason"] = "maximum_iterations"
    elif next_state["early_stopping_stop_reason"] is None and proposal_budget_reached:
        next_state["early_stopping_stop_reason"] = "proposal_budget_reached"
    return next_state
