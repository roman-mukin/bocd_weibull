"""Analytic and numerical checks for discrete hazard transitions."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal

from bocd_weibull import ConstantHazard, Hazard, WeibullHazard


@pytest.mark.parametrize("scale", [0.3, 1.0, 17.0, 1e5, 1e300])
def test_weibull_shape_one_matches_constant_hazard(scale: float) -> None:
    ages = np.array([0, 1, 10, 10**16, np.iinfo(np.int64).max], dtype=np.int64)
    lam = -1.0 / math.expm1(-1.0 / scale)
    constant: Hazard = ConstantHazard(lam)
    weibull: Hazard = WeibullHazard(scale, shape=1.0)

    assert_allclose(
        weibull.log_hazard(ages), constant.log_hazard(ages), rtol=1e-10, atol=0
    )
    assert_allclose(
        weibull.log_survival_step(ages),
        constant.log_survival_step(ages),
        rtol=1e-10,
        atol=0,
    )


@pytest.mark.parametrize("increasing", [False, True])
@settings(derandomize=True)
@given(
    scale_exponent=st.floats(min_value=1.25, max_value=5.0),
    shape_below_one=st.floats(min_value=0.3, max_value=0.99),
    shape_above_one=st.floats(min_value=1.01, max_value=5.0),
    first_age=st.integers(min_value=0, max_value=16),
)
def test_weibull_hazard_monotonicity(
    increasing: bool,
    scale_exponent: float,
    shape_below_one: float,
    shape_above_one: float,
    first_age: int,
) -> None:
    # These ranges keep both transition probabilities resolvable in float64.
    shape = shape_above_one if increasing else shape_below_one
    hazard = WeibullHazard(scale=10**scale_exponent, shape=shape)
    ages = np.arange(first_age, first_age + 17)

    log_hazard = hazard.log_hazard(ages)
    log_survival = hazard.log_survival_step(ages)
    probability = np.exp(log_hazard)
    direction = 1 if increasing else -1

    assert np.all((0 < probability) & (probability < 1))
    assert np.all(direction * np.diff(probability) > 0)
    assert np.all(direction * np.diff(log_survival) < 0)
    assert_allclose(np.logaddexp(log_hazard, log_survival), 0.0, rtol=0, atol=2e-15)


@settings(derandomize=True)
@given(
    scale_exponent=st.floats(min_value=-1.0, max_value=5.0),
    shape=st.floats(min_value=0.3, max_value=5.0),
    max_age=st.integers(min_value=1, max_value=256),
)
def test_weibull_step_survival_telescopes(
    scale_exponent: float, shape: float, max_age: int
) -> None:
    scale = 10**scale_exponent
    ages = np.arange(max_age + 1)
    hazard = WeibullHazard(scale, shape)

    log_survival = np.concatenate(
        ([0.0], np.cumsum(hazard.log_survival_step(ages[:-1])))
    )
    expected_log_survival = -((ages / scale) ** shape)

    assert_allclose(log_survival, expected_log_survival, rtol=1e-10, atol=0)


@pytest.mark.parametrize("scale", [1.0, 1e5])
@pytest.mark.parametrize("shape", [0.3, 5.0])
def test_weibull_transitions_match_analytic_increment(
    scale: float, shape: float
) -> None:
    ages = np.array([0, 1, 3, 12, 100, 10_000])
    hazard = WeibullHazard(scale, shape)
    delta = ((ages + 1) / scale) ** shape - (ages / scale) ** shape

    assert_allclose(hazard.log_survival_step(ages), -delta, rtol=1e-10, atol=0)
    assert_allclose(
        np.exp(hazard.log_hazard(ages)), -np.expm1(-delta), rtol=1e-10, atol=0
    )


def test_constant_hazard_has_geometric_parameters() -> None:
    ages = np.array([[0, 1], [10, 100]])
    hazard = ConstantHazard(lam=4.0)

    assert_array_equal(hazard.log_hazard(ages), np.full(ages.shape, math.log(0.25)))
    assert_array_equal(
        hazard.log_survival_step(ages), np.full(ages.shape, math.log(0.75))
    )


def test_constant_hazard_at_one_ends_every_segment() -> None:
    hazard = ConstantHazard(lam=1.0)
    assert_array_equal(hazard.log_hazard([0, 7]), [0.0, 0.0])
    assert_array_equal(hazard.log_survival_step([0, 7]), [-math.inf, -math.inf])


def test_constant_hazard_preserves_small_transition_probabilities() -> None:
    near_one = ConstantHazard(lam=1.0 + 2.0**-40)
    long_duration = ConstantHazard(lam=1e300)

    assert_allclose(
        near_one.log_survival_step([0]),
        -40.0 * math.log(2.0) - math.log1p(2.0**-40),
        rtol=0,
        atol=1e-14,
    )
    assert_allclose(long_duration.log_survival_step([0]), [-1e-300], rtol=1e-14, atol=0)


def test_weibull_preserves_small_increment_at_large_integer_ages() -> None:
    ages = np.array([10**16, 2**64 - 1], dtype=np.uint64)
    hazard = WeibullHazard(scale=1.0, shape=0.5)
    # Rationalizing the square-root difference gives an independent formula.
    expected = [1.0 / (math.sqrt(int(age) + 1) + math.sqrt(int(age))) for age in ages]

    assert_allclose(-hazard.log_survival_step(ages), expected, rtol=1e-13, atol=0)


def test_weibull_preserves_unit_increment_when_age_equals_scale() -> None:
    age = 2**63
    hazard = WeibullHazard(scale=float(age), shape=float(age))
    # At this age, (1 + 1 / age)**age equals e to float64 precision.
    assert_allclose(
        -hazard.log_survival_step(np.array([age], dtype=np.uint64)),
        [math.expm1(1.0)],
        rtol=1e-14,
        atol=0,
    )


def test_weibull_log_hazard_near_both_probability_endpoints() -> None:
    near_certain = WeibullHazard(scale=0.01, shape=1.0)
    tiny = WeibullHazard(scale=1e200, shape=2.0)
    saturated = WeibullHazard(scale=1e-200, shape=2.0)

    with np.errstate(all="raise"):
        assert_allclose(
            near_certain.log_hazard([0]),
            [math.log1p(-math.exp(-100.0))],
            rtol=2e-13,
            atol=0,
        )
        assert_allclose(
            tiny.log_hazard([0]), [-2 * math.log(1e200)], rtol=1e-14, atol=0
        )
        assert_array_equal(tiny.log_survival_step([0]), [0.0])
        assert_array_equal(saturated.log_hazard([0, 1]), [0.0, 0.0])
        assert_array_equal(saturated.log_survival_step([0, 1]), [-math.inf, -math.inf])


@pytest.mark.parametrize("lam", [-1.0, 0.0, 0.99, math.inf, -math.inf, math.nan])
def test_constant_hazard_rejects_invalid_mean_duration(lam: float) -> None:
    with pytest.raises(ValueError, match="lam"):
        ConstantHazard(lam)


@pytest.mark.parametrize("value", [-1.0, 0.0, math.inf, -math.inf, math.nan])
def test_weibull_hazard_rejects_invalid_parameters(value: float) -> None:
    with pytest.raises(ValueError, match="scale"):
        WeibullHazard(scale=value, shape=1.0)
    with pytest.raises(ValueError, match="shape"):
        WeibullHazard(scale=1.0, shape=value)


@pytest.mark.parametrize("hazard", [ConstantHazard(4.0), WeibullHazard(4.0, 1.5)])
def test_built_in_hazards_validate_ages_and_preserve_shape(
    hazard: ConstantHazard | WeibullHazard,
) -> None:
    for evaluate in (hazard.log_hazard, hazard.log_survival_step):
        for invalid_age in (-1, 0.5, math.nan, True):
            with pytest.raises(ValueError, match="nonnegative integer"):
                evaluate([invalid_age])
        for ages in (
            np.array(0),
            np.empty((0, 2), dtype=np.int64),
            np.arange(6).reshape(2, 3),
        ):
            result = evaluate(ages)
            assert isinstance(result, np.ndarray)
            assert result.shape == ages.shape
            assert result.dtype == np.float64
