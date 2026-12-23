"""Uniform categorical random search compatible with the NSGA-II runner."""

from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from nas.search_space import CHOICES, Genome, validate_choices, validate_genome
from nas.optimization import nsga2
from nas.optimization.common import (
    DuplicatePolicy, check_iterations, initial_population as initial_population_positions,
)
from nas.optimization.fitness import objectives


STRATEGY_NAME = "uniform_random"


def uniform_random_search(evaluator, population=8, iterations=50, seed=0, choices=CHOICES,
                          crossover_probability=1.0, mutation_probability=None, archive_size=100,
                          on_generation=None, initial_population=None, budget=None, duplicate_policy="reuse",
                          resume_state=None):
    """Return all evaluated proposals using uniform categorical offspring."""
    check_iterations(iterations)
    if population < 2:
        raise ValueError("NSGA-II needs at least two individuals")
    choices = validate_choices(choices)
    initial_population = population if initial_population is None else initial_population
    if isinstance(initial_population, bool) or not isinstance(initial_population, int) or initial_population < 2:
        raise ValueError("Invalid initial_population")
    maximum = initial_population + population * (iterations - 1)
    budget = maximum if budget is None else budget
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < initial_population or budget > maximum:
        raise ValueError("Invalid initial_population or proposal budget")
    if not isinstance(archive_size, int) or isinstance(archive_size, bool) or archive_size < 1:
        raise ValueError("archive_size must be a positive integer")
    if mutation_probability is None:
        mutation_probability = 1 / len(choices)
    if (not math.isfinite(crossover_probability) or not 0 <= crossover_probability <= 1
            or not math.isfinite(mutation_probability) or not 0 <= mutation_probability <= 1):
        raise ValueError("Crossover and mutation probabilities must be between zero and one")
    rng = np.random.default_rng(seed)
    duplicates = DuplicatePolicy(choices, duplicate_policy, budget)

    def evaluate(genome):
        validate_genome(genome, choices)
        genome = duplicates.select(genome, rng)
        return nsga2.MultiEvaluation(genome, objectives(evaluator(genome)))

    if resume_state is None:
        _, positions = initial_population_positions(seed, initial_population)
        current = [evaluate(Genome.decode(position, choices)) for position in positions]
        history = current.copy()
        archive = nsga2.update_archive([], current, archive_size)
        if len(current) > population:
            rank, distance = nsga2.ranking(current)
            current = [current[i] for i in sorted(
                range(len(current)), key=lambda i: (rank[i], -distance[i]))[:population]]
        completed_iterations = 1
        if on_generation is not None:
            if on_generation(1, current, archive, rng.bit_generator.state) is True:
                return history
    else:
        completed_iterations = resume_state.get("completed_iterations")
        restored_history = resume_state.get("history")
        restored_population = resume_state.get("population")
        restored_archive = resume_state.get("archive")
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
                or not 2 <= len(restored_population) <= population
                or not isinstance(restored_archive, list)
                or not restored_archive
                or not isinstance(rng_state, dict)):
            raise ValueError("Invalid NSGA-II resume state")
        for item in (*restored_history, *restored_population, *restored_archive):
            if not isinstance(item, nsga2.MultiEvaluation):
                raise ValueError("Invalid NSGA-II resume evaluation")
            validate_genome(item.genome, choices)
            objectives({"macro_f1": -item.objectives[0], "loss": item.objectives[1],
                        "parameters": item.objectives[2], "flops": item.objectives[3]})
        history = list(restored_history)
        current = list(restored_population)
        archive = list(restored_archive)
        duplicates.seen = {item.genome for item in history}
        try:
            rng.bit_generator.state = rng_state
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid NSGA-II resume RNG state") from exc

    while completed_iterations < iterations and len(history) < budget:
        generation = completed_iterations + 1
        offspring = []
        for _ in range(min(population, budget - len(history))):
            genome = Genome(*(options[int(rng.integers(len(options)))]
                              for options in choices))
            offspring.append(evaluate(genome))
        history.extend(offspring)
        archive = nsga2.update_archive(archive, offspring, archive_size)
        combined = current + offspring
        next_population = []
        for front in nsga2.fronts(combined):
            distance = nsga2.crowding(combined, front)
            ordered = sorted(front, key=lambda i: -distance[i])
            next_population.extend(combined[i] for i in ordered[:population - len(next_population)])
            if len(next_population) == population:
                break
        current = next_population
        completed_iterations = generation
        if on_generation is not None:
            if on_generation(generation, current, archive,
                             rng.bit_generator.state) is True:
                break
    return history


def install():
    """Install this strategy as NSGA-II search and return a restore function."""
    original_search = nsga2.search
    nsga2.search = uniform_random_search

    def restore():
        nsga2.search = original_search

    return restore


@contextmanager
def installed():
    restore = install()
    try:
        yield
    finally:
        restore()


def module_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
