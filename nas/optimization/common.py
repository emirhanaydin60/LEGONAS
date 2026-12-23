from dataclasses import dataclass
import itertools
import math
from typing import Callable

import numpy as np

from nas.search_space import CHOICES, Genome


@dataclass(frozen=True)
class Evaluation:
    genome: Genome
    score: float


def evaluate(position, objective: Callable[[Genome], float]):
    genome = Genome.decode(position, CHOICES)
    score = float(objective(genome))
    if not math.isfinite(score):
        raise ValueError(f"Non-finite objective for {genome}: {score}")
    return Evaluation(genome, score)


def initial_population(seed, population):
    if population < 1:
        raise ValueError("population must be positive")
    rng = np.random.default_rng(seed)
    return rng, rng.random((population, len(CHOICES)))


def check_iterations(iterations):
    if iterations < 1:
        raise ValueError("iterations must be positive")


class DuplicatePolicy:
    def __init__(self, choices, policy, budget):
        if policy not in ("reuse", "resample"):
            raise ValueError("duplicate_policy must be reuse or resample")
        self.policy = policy
        self.seen = set()
        self.candidates = (tuple(Genome(*values) for values in itertools.product(*choices))
                           if policy == "resample" else ())
        if self.candidates and budget > len(self.candidates):
            raise ValueError("Unique proposal budget exceeds the search space")

    def select(self, genome, rng):
        if self.policy == "resample" and genome in self.seen:
            remaining = [candidate for candidate in self.candidates if candidate not in self.seen]
            if not remaining:
                raise ValueError("Search space is exhausted")
            genome = remaining[int(rng.integers(len(remaining)))]
        self.seen.add(genome)
        return genome
