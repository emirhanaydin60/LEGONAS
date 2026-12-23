import pytest

from nas.optimization.pareto import front_quality, hypervolume


def test_exact_hypervolume_and_outside_reference():
    assert hypervolume([(0.2, 0.2), (0.1, 0.8), (0.5, 0.5)], (1, 1)) == pytest.approx(.66)
    assert hypervolume([(0, 0, 0, 0)], (1, 1, 1, 1)) == 1
    assert hypervolume([(2, 0)], (1, 1)) == 0
    with pytest.raises(ValueError):
        hypervolume([(float("nan"), 0)], (1, 1))


def test_front_quality_deduplicates_and_counts_outside():
    bounds = {"macro_f1": [0, 1], "loss": [0, 1], "parameters": [0, 10], "flops": [0, 10]}
    quality = front_quality([(-.5, .5, 5, 5), (-.5, .5, 5, 5), (-.9, 2, 1, 1)],
                            bounds, [1, 1, 1, 1])
    assert quality["unique_objective_points"] == 2
    assert quality["outside_reference_count"] == 1
    assert quality["hypervolume"] == pytest.approx(.5 ** 4)
