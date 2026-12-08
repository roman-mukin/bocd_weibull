"""Residual-time forecasts against geometric and discrete Weibull laws."""

import copy
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import geom

from bocd_weibull import (
    BOCD,
    ConstantHazard,
    GaussianUnknownMean,
    WeibullHazard,
    prob_change_within,
    time_to_next_change,
)


@pytest.mark.parametrize("lam", [4.0, 1000.0])
def test_constant_hazard_forecast_is_geometric(lam: float) -> None:
    detector = BOCD(GaussianUnknownMean(0, 1, 1), ConstantHazard(lam), max_run_length=6)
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


def _weibull_detector(samples: int, **options: int) -> BOCD:
    detector = BOCD(GaussianUnknownMean(0, 4, 1), WeibullHazard(20, 4), **options)
    for x in np.random.default_rng(0).normal(0, 1, size=samples):
        detector.update(x)
    return detector


@pytest.mark.parametrize("options", [{}, {"max_run_length": 12}])
def test_first_forecast_step_is_the_next_change_probability(
    options: dict[str, int],
) -> None:
    # Regression: step one once skipped the change before the next sample and
    # counted the second change of the run that ends there.
    detector = _weibull_detector(18, **options)
    forecast = time_to_next_change(detector, 5)

    assert detector.next_change_probability > 0.01
    assert_allclose(forecast.pmf[0], detector.next_change_probability, rtol=1e-13)
    assert_allclose(
        prob_change_within(detector, 1), detector.next_change_probability, rtol=1e-13
    )
    assert_allclose(
        forecast.pmf.sum() + forecast.tail_probability, 1, rtol=0, atol=1e-14
    )


def test_forecast_mixes_discrete_weibull_residual_times() -> None:
    scale, shape = 20.0, 4.0
    detector = _weibull_detector(18)
    weights = detector.run_length_posterior
    ages = np.arange(weights.size)[:, None]
    steps = np.arange(51)

    def survival(age: np.ndarray) -> np.ndarray:
        return np.exp(-((age / scale) ** shape))

    # From run length r, the k-th next sample starts a segment with
    # probability (S(r + k - 1) - S(r + k)) / S(r).
    conditional = survival(ages + steps) / survival(ages)
    mixture = weights @ conditional
    forecast = time_to_next_change(detector, 50)

    assert_allclose(forecast.pmf, -np.diff(mixture), rtol=1e-11, atol=1e-15)
    assert_allclose(forecast.cdf, 1 - mixture[1:], rtol=0, atol=1e-14)
    assert_allclose(forecast.tail_probability, mixture[-1], rtol=1e-11, atol=0)
    assert np.all((0 <= forecast.cdf) & (forecast.cdf <= 1))
    assert np.all(np.diff(forecast.cdf) >= 0)
    assert_allclose(
        prob_change_within(detector, 7), forecast.cdf[6], rtol=1e-13, atol=0
    )
    assert_allclose(detector.run_length_posterior, weights, rtol=0, atol=0)


@pytest.mark.parametrize("cap", [None, 10])
def test_forecast_matches_a_rollout_over_missing_samples(cap: int | None) -> None:
    # With no data, a change within h samples means the run is shorter than h.
    detector = BOCD(
        GaussianUnknownMean(0, 4, 1),
        WeibullHazard(20, 4),
        max_run_length=cap,
        nan_policy="missing",
    )
    for x in np.random.default_rng(0).normal(0, 1, size=18):
        detector.update(x)
    forecast = time_to_next_change(detector, 10)
    for horizon in range(1, 11):
        rollout = copy.deepcopy(detector)
        for _ in range(horizon):
            rollout.update(math.nan)
        expected = rollout.recent_change_probability(horizon)
        assert_allclose(prob_change_within(detector, horizon), expected, rtol=1e-12)
        assert_allclose(forecast.cdf[horizon - 1], expected, rtol=1e-12)


def test_forecast_before_any_sample_counts_no_change_before_it() -> None:
    scale, shape = 4.0, 2.0
    detector = BOCD(GaussianUnknownMean(0, 1, 1), WeibullHazard(scale, shape))
    forecast = time_to_next_change(detector, 6)
    survival = np.exp(-((np.arange(6) / scale) ** shape))
    # The first sample starts a run, so the k-th sample ends it with P(D = k - 1).
    assert forecast.pmf[0] == 0.0
    assert_allclose(forecast.pmf[1:], -np.diff(survival)[:5], rtol=1e-12)
    assert detector.next_change_probability == 0.0
    assert prob_change_within(detector, 1) == 0.0


def test_certain_change_occurs_on_the_next_step() -> None:
    detector = BOCD(GaussianUnknownMean(0, 1, 1), ConstantHazard(1))
    detector.update(0.0)
    forecast = time_to_next_change(detector, 3)
    assert_allclose(forecast.pmf, [1, 0, 0], atol=0, rtol=0)
    assert_allclose(forecast.cdf, [1, 1, 1], atol=0, rtol=0)
    assert forecast.tail_probability == 0
    assert prob_change_within(detector, 1) == 1


def test_forecast_handles_zero_horizon_and_small_probabilities() -> None:
    detector = BOCD(GaussianUnknownMean(0, 1, 1), ConstantHazard(1e20))
    detector.update(0.0)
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
    detector = BOCD(GaussianUnknownMean(0, 1, 1), WeibullHazard(1e-308, 1))
    with np.errstate(over="raise"):
        forecast = time_to_next_change(detector, 3)
        assert prob_change_within(detector, 3) == 1.0
    assert_allclose(forecast.pmf, [0.0, 1.0, 0.0], rtol=0, atol=0)
    assert forecast.tail_probability == 0.0
