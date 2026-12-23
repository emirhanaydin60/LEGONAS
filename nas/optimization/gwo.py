import numpy as np

from .common import check_iterations, evaluate, initial_population


def search(objective, population=8, iterations=10, seed=0):
    """Canonical GWO update in continuous space, decoded into categorical bins."""
    check_iterations(iterations)
    if population < 3:
        raise ValueError("GWO needs at least three wolves")
    rng, positions = initial_population(seed, population)
    history = []
    leaders = []
    for iteration in range(iterations):
        evaluations = [evaluate(position, objective) for position in positions]
        history.extend(evaluations)
        leaders.extend((e.score, position.copy()) for e, position in zip(evaluations, positions))
        leaders.sort(key=lambda pair: pair[0])
        leaders = leaders[:3]
        if iteration == iterations - 1:
            break
        a = 2.0 * (1.0 - iteration / iterations)
        candidates = []
        for _, leader in leaders:
            r1 = rng.random(positions.shape)
            r2 = rng.random(positions.shape)
            A = 2 * a * r1 - a
            C = 2 * r2
            candidates.append(leader - A * np.abs(C * leader - positions))
        positions = np.clip(np.mean(candidates, axis=0), 0.0, 1.0)
    return history
