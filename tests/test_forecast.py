"""Residual-time forecasts against geometric and discrete Weibull laws."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import geom

from bocd_weibull import (
    BOCPD,
    ConstantHazard,
    GaussianUnknownMean,
    WeibullHazard,
    prob_change_within,
    time_to_next_change,
)


@pytest.mark.parametrize("lam", [4.0, 1000.0])
def test_constant_hazard_forecast_is_geometric(lam: float) -> None:
    detector = BOCPD(
        GaussianUnknownMean(0, 1, 1), ConstantHazard(lam), max_run_length=6
    )
    detector.detect([0.1, 1.4, -0.1, 2.3])
    horizon = 30
    steps = np.arange(1, horizon + 1)
    forecast = time_to_next_change(detector, horizon)
    expected = geom(1 / lam)

    assert_allclose(forecast.pmf, expected.pmf(steps), rtol=1e-13, atol=0)
    assert_allclose(forecast.cdf, expected.cdf(steps), rtol=1e-13, atol=0)
    assert_allclose(forecast.tail_probability, expected.sf(horizon), atol=1e-14)
    assert_allclose(
        prob_change_within(detector, horizon), expected.cdf(horizon), atol=1e-14
    )


def test_certain_change_occurs_on_the_next_step() -> None:
    detector = BOCPD(GaussianUnknownMean(0, 1, 1), ConstantHazard(1))
    forecast = time_to_next_change(detector, 3)
    assert_allclose(forecast.pmf, [1, 0, 0], atol=0, rtol=0)
    assert_allclose(forecast.cdf, [1, 1, 1], atol=0, rtol=0)
    assert forecast.tail_probability == 0
    assert prob_change_within(detector, 1) == 1


def test_weibull_forecast_is_a_two_age_survival_mixture() -> None:
    scale, shape = 4.0, 2.0
    detector = BOCPD(GaussianUnknownMean(0, 1, 1), WeibullHazard(scale, shape))
    detector.update(0.5)
    weights = detector.run_length_posterior
    ages = np.array([0, 1])[:, None]
    steps = np.arange(51)
    survival = np.exp(-(((ages + steps) / scale) ** shape - (ages / scale) ** shape))
    forecast = time_to_next_change(detector, 50)
    mixture = weights @ survival

    assert_allclose(forecast.pmf, -np.diff(mixture), rtol=1e-12, atol=1e-15)
    assert_allclose(forecast.cdf, 1 - mixture[1:], rtol=0, atol=1e-14)
    assert_allclose(forecast.tail_probability, mixture[-1], rtol=1e-12, atol=0)
    assert_allclose(
        forecast.pmf.sum() + forecast.tail_probability, 1, rtol=0, atol=1e-14
    )
    assert np.all((0 <= forecast.cdf) & (forecast.cdf <= 1))
    assert np.all(np.diff(forecast.cdf) >= 0)
    assert_allclose(
        prob_change_within(detector, 7), forecast.cdf[6], rtol=1e-13, atol=0
    )
    assert_allclose(detector.run_length_posterior, weights, rtol=0, atol=0)


def test_forecast_handles_zero_horizon_and_small_probabilities() -> None:
    detector = BOCPD(GaussianUnknownMean(0, 1, 1), ConstantHazard(1e20))
    zero = time_to_next_change(detector, 0)
    assert zero.pmf.size == zero.cdf.size == 0
    assert zero.tail_probability == 1
    assert prob_change_within(detector, 0) == 0
    assert np.isclose(prob_change_within(detector, 5), 5e-20, rtol=1e-13, atol=0)
    with pytest.raises(ValueError, match="horizon"):
        time_to_next_change(detector, -1)
    with pytest.raises(TypeError, match="horizon"):
        prob_change_within(detector, True)


def test_forecast_handles_cumulative_hazard_beyond_float64_range() -> None:
    detector = BOCPD(GaussianUnknownMean(0, 1, 1), WeibullHazard(1e-308, 1))
    with np.errstate(over="raise"):
        forecast = time_to_next_change(detector, 3)
        assert prob_change_within(detector, 3) == 1.0
    assert_allclose(forecast.pmf, [1.0, 0.0, 0.0], rtol=0, atol=0)
    assert forecast.tail_probability == 0.0
