"""Regularized (aging) evolution over categorical architectures."""

import math
from collections import deque

import numpy as np

from nas.search_space import CHOICES, Genome, validate_choices, validate_genome
from .common import DuplicatePolicy, Evaluation, check_iterations


def search(evaluator, population=8, iterations=50, seed=0, tournament_size=3, choices=CHOICES,
           on_generation=None, initial_population=None, budget=None, mutation_probability=1.0,
           duplicate_policy="reuse", resume_state=None):
    """Evaluate up to the proposal budget, retiring the oldest at capacity."""
    check_iterations(iterations)
    if population < 1:
        raise ValueError("population must be positive")
    if not isinstance(tournament_size, int) or tournament_size < 1:
        raise ValueError("tournament_size must be a positive integer")
    if not math.isfinite(mutation_probability) or not 0 <= mutation_probability <= 1:
        raise ValueError("mutation_probability must be between zero and one")
    choices = validate_choices(choices)
    initial_population = population if initial_population is None else initial_population
    if isinstance(initial_population, bool) or not isinstance(initial_population, int) or initial_population < 1:
        raise ValueError("Invalid initial_population")
    maximum = initial_population + population * (iterations - 1)
    budget = maximum if budget is None else budget
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < initial_population or budget > maximum:
        raise ValueError("Invalid initial_population or proposal budget")
    rng = np.random.default_rng(seed)
    duplicates = DuplicatePolicy(choices, duplicate_policy, budget)
    current = deque()
    history = []

    def evaluate(genome):
        validate_genome(genome, choices)
        genome = duplicates.select(genome, rng)
        score = float(evaluator(genome))
        if not math.isfinite(score):
            raise ValueError(f"Non-finite objective for {genome}: {score}")
        result = Evaluation(genome, score)
        current.append(result)
        history.append(result)

    if resume_state is None:
        for _ in range(initial_population):
            evaluate(Genome(*(options[int(rng.integers(len(options)))] for options in choices)))
            if len(current) > population:
                current.popleft()
        completed_iterations = 1
        if on_generation is not None:
            if on_generation(1, list(current), rng.bit_generator.state) is True:
                return history
    else:
        completed_iterations = resume_state.get("completed_iterations")
        restored_history = resume_state.get("history")
        restored_population = resume_state.get("population")
        rng_state = resume_state.get("rng")
        expected_history = min(
            budget, initial_population + population * (completed_iterations - 1)
        ) if isinstance(completed_iterations, int) else -1
        if (isinstance(completed_iterations, bool)
                or not isinstance(completed_iterations, int)
                or not 1 <= completed_iterations <= iterations
                or not isinstance(restored_history, list)
                or len(restored_history) != expected_history
                or not isinstance(restored_population, list)
                or not 1 <= len(restored_population) <= population
                or not isinstance(rng_state, dict)):
            raise ValueError("Invalid Evolution resume state")
        for item in restored_history:
            if not isinstance(item, Evaluation) or not math.isfinite(item.score):
                raise ValueError("Invalid Evolution resume history")
            validate_genome(item.genome, choices)
        for item in restored_population:
            if not isinstance(item, Evaluation) or not math.isfinite(item.score):
                raise ValueError("Invalid Evolution resume population")
            validate_genome(item.genome, choices)
        history = list(restored_history)
        current = deque(restored_population)
        duplicates.seen = {item.genome for item in history}
        try:
            rng.bit_generator.state = rng_state
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid Evolution resume RNG state") from exc

    while completed_iterations < iterations and len(history) < budget:
        candidates_this_iteration = min(population, budget - len(history))
        for _ in range(candidates_this_iteration):
            sample = rng.choice(len(current), size=min(tournament_size, len(current)), replace=False)
            parent = min((current[int(index)] for index in sample), key=lambda item: item.score)
            genes = list(parent.genome.values())
            mutable = [i for i, options in enumerate(choices) if len(options) > 1]
            if mutable and rng.random() < mutation_probability:
                position = mutable[int(rng.integers(len(mutable)))]
                options = [choice for choice in choices[position] if choice != genes[position]]
                genes[position] = options[int(rng.integers(len(options)))]
            evaluate(Genome(*genes))
            if len(current) > population:
                current.popleft()
        completed_iterations += 1
        if on_generation is not None and on_generation(
                completed_iterations, list(current), rng.bit_generator.state) is True:
            break
    return history
