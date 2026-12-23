"""Fixed-reference, minimizing objective functions."""

import math

NAMES = ("macro_f1", "loss", "parameters", "flops")
DEFAULT_WEIGHTS = {"macro_f1": .4, "loss": .3, "parameters": .2, "flops": .1}
EVOLUTION_WEIGHTS = {"macro_f1": .45, "loss": .35, "parameters": .1, "flops": .1}


def evolution_fitness_components(metrics, bounds, weights=EVOLUTION_WEIGHTS):
    """Return fixed-reference Evolution fitness terms and their weighted sum."""
    objectives(metrics)
    if set(bounds) != set(NAMES) or set(weights) != set(NAMES):
        raise ValueError(f"Bounds and weights must contain exactly {NAMES}")
    if (any(not math.isfinite(float(weight)) or weight < 0
            for weight in weights.values())
            or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9)):
        raise ValueError("Weights must be finite, nonnegative, and sum to one")
    for name in NAMES:
        limits = bounds[name]
        if not isinstance(limits, (list, tuple)) or len(limits) != 2:
            raise ValueError(f"Invalid bounds for {name}: {limits}")
        low, high = map(float, limits)
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            raise ValueError(f"Invalid bounds for {name}: {limits}")
    parameter_reference = float(bounds["parameters"][1])
    flops_reference = float(bounds["flops"][1])
    if float(bounds["parameters"][0]) != 0 or float(bounds["flops"][0]) != 0:
        raise ValueError("Evolution parameter and FLOPs references must start at zero")
    if parameter_reference <= 0 or flops_reference <= 0:
        raise ValueError("Evolution parameter and FLOPs references must be positive")
    if metrics["parameters"] > parameter_reference or metrics["flops"] > flops_reference:
        raise ValueError("Candidate cost exceeds the fixed Evolution normalization reference")

    normalized = {
        "macro_f1": 1.0 - float(metrics["macro_f1"]),
        "loss": float(metrics["loss"]) / math.log(10.0),
        "parameters": float(metrics["parameters"]) / parameter_reference,
        "flops": float(metrics["flops"]) / flops_reference,
    }
    components = {name: float(weights[name]) * value
                  for name, value in normalized.items()}
    total = math.fsum(components.values())
    if not all(math.isfinite(value) for value in (*normalized.values(), *components.values(), total)):
        raise ValueError("Evolution fitness produced a non-finite value")
    return {
        "normalized_components": normalized,
        "weighted_components": components,
        "total": total,
        "references": {
            "loss_denominator": math.log(10.0),
            "parameters": parameter_reference,
            "flops": flops_reference,
        },
        "weights": dict(weights),
    }


def evolution_fitness_protocol(bounds, weights=EVOLUTION_WEIGHTS):
    """Describe the fixed Evolution objective for experiment metadata."""
    components = evolution_fitness_components(
        {"macro_f1": .5, "loss": 1.0, "parameters": 0.0, "flops": 0.0},
        bounds, weights)
    return {
        "mode": "weighted",
        "direction": "minimize",
        "formula": (
            f"{weights['macro_f1']:g}*(1-macro_f1) + "
            f"{weights['loss']:g}*(loss/ln(10)) + "
            f"{weights['parameters']:g}*(parameters/parameter_reference) + "
            f"{weights['flops']:g}*(flops/flops_reference)"
        ),
        "weights": components["weights"],
        "references": components["references"],
        "normalization": {
            "macro_f1": "1 - macro_f1",
            "loss": "loss / ln(10)",
            "parameters": "parameters / parameter_reference",
            "flops": "flops / flops_reference",
        },
    }


def objectives(metrics):
    values = tuple(float(metrics[name]) for name in NAMES)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Objective metrics must be finite")
    if not 0 <= values[0] <= 1 or any(v < 0 for v in values[1:]):
        raise ValueError("Invalid objective metrics")
    return (-values[0], *values[1:])


def weighted_fitness(metrics, bounds, weights=DEFAULT_WEIGHTS):
    objectives(metrics)
    if set(bounds) != set(NAMES) or set(weights) != set(NAMES):
        raise ValueError(f"Bounds and weights must contain exactly {NAMES}")
    if (any(not math.isfinite(float(w)) or w < 0 for w in weights.values())
            or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9)):
        raise ValueError("Weights must be finite, nonnegative, and sum to one")
    total = 0.0
    for name in NAMES:
        low, high = map(float, bounds[name])
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            raise ValueError(f"Invalid bounds for {name}: {bounds[name]}")
        normalized = (float(metrics[name]) - low) / (high - low)
        total += weights[name] * (1 - normalized if name == "macro_f1" else normalized)
    return total


def dominates(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Objective vectors must have equal, nonzero lengths")
    if not all(math.isfinite(float(x)) for x in (*a, *b)):
        raise ValueError("Objective vectors must be finite")
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def pareto_indices(vectors):
    return [i for i, vector in enumerate(vectors)
            if not any(j != i and dominates(other, vector)
                       for j, other in enumerate(vectors))]
