import numpy as np

from .common import check_iterations, evaluate, initial_population


def search(objective, population=8, iterations=10, seed=0,
           inertia=0.7, cognitive=1.5, social=1.5):
    """Global-best PSO; initial velocity is zero and positions are clipped."""
    check_iterations(iterations)
    if not all(np.isfinite(v) and v >= 0 for v in (inertia, cognitive, social)):
        raise ValueError("PSO coefficients must be finite and nonnegative")
    rng, positions = initial_population(seed, population)
    velocity = np.zeros_like(positions)
    personal = positions.copy()
    personal_scores = np.full(population, np.inf)
    history = []
    for iteration in range(iterations):
        evaluations = [evaluate(position, objective) for position in positions]
        history.extend(evaluations)
        scores = np.array([evaluation.score for evaluation in evaluations])
        improved = scores < personal_scores
        personal[improved] = positions[improved]
        personal_scores[improved] = scores[improved]
        best = personal[np.argmin(personal_scores)].copy()
        if iteration < iterations - 1:
            velocity = (inertia * velocity
                        + cognitive * rng.random(positions.shape) * (personal - positions)
                        + social * rng.random(positions.shape) * (best - positions))
            positions = np.clip(positions + velocity, 0.0, 1.0)
    return history
