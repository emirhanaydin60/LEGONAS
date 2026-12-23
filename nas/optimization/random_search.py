from .common import check_iterations, evaluate, initial_population


def search(objective, population=8, iterations=10, seed=0):
    check_iterations(iterations)
    rng, positions = initial_population(seed, population)
    history = []
    for iteration in range(iterations):
        if iteration:
            positions = rng.random(positions.shape)
        history.extend(evaluate(position, objective) for position in positions)
    return history
