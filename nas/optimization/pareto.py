"""Normalized Pareto-front quality metrics with a fixed reference point."""

import math

from .fitness import NAMES, pareto_indices


def normalize_objectives(vector, bounds):
    if len(vector) != len(NAMES) or set(bounds) != set(NAMES):
        raise ValueError("Four objectives and matching fixed bounds are required")
    values = (-vector[0], *vector[1:])
    normalized = []
    for name, value in zip(NAMES, values):
        low, high = map(float, bounds[name])
        if not math.isfinite(low) or not math.isfinite(high) or high <= low or not math.isfinite(value):
            raise ValueError(f"Invalid objective or bounds for {name}")
        v = (value - low) / (high - low)
        normalized.append(1 - v if name == "macro_f1" else v)
    return tuple(normalized)


def hypervolume(points, reference):
    """Exact dominated volume via recursive dimension sweep, minimizing all axes."""
    reference = tuple(map(float, reference))
    if not reference or not all(math.isfinite(x) for x in reference):
        raise ValueError("Reference must contain finite values")
    valid = set()
    for point in points:
        point = tuple(map(float, point))
        if len(point) != len(reference) or not all(math.isfinite(x) for x in point):
            raise ValueError("Invalid point or objective dimension")
        if all(x <= r for x, r in zip(point, reference)):
            valid.add(point)
    valid = sorted(valid)
    if not valid:
        return 0.0
    valid = [valid[i] for i in pareto_indices(valid)]

    def sweep(vectors, ref):
        if len(ref) == 1:
            return ref[0] - min(v[0] for v in vectors)
        edges = sorted({v[0] for v in vectors} | {ref[0]})
        volume = 0.0
        for lower, upper in zip(edges, edges[1:]):
            active = [v[1:] for v in vectors if v[0] <= lower]
            if active:
                volume += (upper - lower) * sweep(active, ref[1:])
        return volume

    return sweep(valid, reference)


def front_quality(vectors, bounds, reference):
    reference = tuple(map(float, reference))
    if len(reference) != len(NAMES) or not all(math.isfinite(x) for x in reference):
        raise ValueError("Reference must contain four finite values")
    points = sorted(set(normalize_objectives(vector, bounds) for vector in vectors))
    if not points:
        raise ValueError("Cannot measure an empty front")
    distances = []
    if len(points) > 1:
        for i, point in enumerate(points):
            distances.append(min(math.dist(point, other) for j, other in enumerate(points) if i != j))
    return {"unique_objective_points": len(points),
            "hypervolume": hypervolume(points, reference),
            "mean_nearest_neighbor_distance": sum(distances) / len(distances) if distances else 0.0,
            "outside_reference_count": sum(any(x > r for x, r in zip(point, reference)) for point in points),
            "normalized_reference": list(reference)}
