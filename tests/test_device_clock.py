"""Device-age hazard clock: a power law change process that never restarts."""

import copy
import itertools
import math
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray
from scipy.stats import multivariate_normal

from bocd_weibull import (
    BOCD,
    ConstantHazard,
    GaussianUnknownMean,
    WeibullHazard,
    fit_hazard,
    prob_change_within,
    time_to_next_change,
)
from bocd_weibull.fit import _log_evidence_device, _segment_log_likelihoods

_PRIOR_VARIANCE = 1.4
_NOISE_VARIANCE = 0.6
_SCALE, _SHAPE = 6.0, 2.5
_SERIES = np.array([-0.5, 0.1, 0.2, -0.1, 3.0, 2.9, 2.5, -0.3])
_MODEL = GaussianUnknownMean(0, _PRIOR_VARIANCE, _NOISE_VARIANCE)


def _survival(age: float) -> float:
    return math.exp(-((age / _SCALE) ** _SHAPE))


def _hazard(age: int) -> float:
    return 1.0 - _survival(age + 1) / _survival(age)


def _segment_likelihood(values: NDArray[np.float64]) -> float:
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return 1.0
    covariance = np.eye(observed.size) * _NOISE_VARIANCE + _PRIOR_VARIANCE
    return float(multivariate_normal.pdf(observed, cov=covariance))


def _enumerate(
    data: NDArray[np.float64], device_age: int
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """Sum every placement of change points under the device-age prior.

    A change between samples ``j`` and ``j + 1`` has probability
    ``H(device_age + j)``, whatever happened before. Returns the run-length
    posterior, the log evidence, and the posterior of the start of a segment
    that began inside the data.
    """
    size = data.size
    run_length = np.zeros(size)
    segment_start = np.zeros(size)
    evidence = 0.0
    for boundaries in itertools.product((False, True), repeat=size - 1):
        starts = [0] + [i + 1 for i, boundary in enumerate(boundaries) if boundary]
        ends = [*starts[1:], size]
        weight = math.prod(
            _segment_likelihood(data[s:e]) for s, e in zip(starts, ends, strict=True)
        )
        for j, boundary in enumerate(boundaries):
            change = _hazard(device_age + j)
            weight *= change if boundary else 1.0 - change
        run_length[size - 1 - starts[-1]] += weight
        evidence += weight
        if len(starts) > 1:
            segment_start[starts[-1]] += weight
    return run_length / evidence, math.log(evidence), segment_start / evidence


@pytest.mark.parametrize(
    ("data", "device_age"),
    [
        (_SERIES, 0),
        (_SERIES, 7),
        (np.where(np.isin(np.arange(8), [0, 5]), np.nan, _SERIES), 3),
    ],
    ids=["new-device", "aged-device", "missing"],
)
def test_device_clock_matches_all_segmentations(
    data: NDArray[np.float64], device_age: int
) -> None:
    detector = BOCD(
        _MODEL,
        WeibullHazard(_SCALE, _SHAPE),
        clock="device",
        device_age=device_age,
        nan_policy="missing",
    )
    for end, x in enumerate(data, start=1):
        result = detector.update(x)
        posterior, log_evidence, start = _enumerate(data[:end], device_age)
        assert_allclose(result.run_length_posterior, posterior, rtol=1e-11, atol=1e-13)
        assert_allclose(result.log_evidence, log_evidence, rtol=0, atol=1e-11)
        # The next change depends on the device age alone.
        assert_allclose(
            result.next_change_probability,
            _hazard(device_age + end - 1),
            rtol=1e-12,
        )
        for window in range(1, end + 2):
            expected = start[max(1, end - window) :].sum()
            assert_allclose(
                result.recent_change_probability(window), expected, atol=1e-12
            )
        assert_allclose(
            result.change_since_start_probability(), start[1:].sum(), atol=1e-12
        )


@pytest.mark.parametrize("cap", [None, 6])
def test_constant_hazard_is_the_same_under_both_clocks(cap: int | None) -> None:
    data = np.random.default_rng(5).normal(size=40)
    by_run = BOCD(_MODEL, ConstantHazard(9), cap)
    by_device = BOCD(_MODEL, ConstantHazard(9), cap, clock="device")
    for x in data:
        expected, actual = by_run.update(x), by_device.update(x)
        assert_array_equal(actual.run_length_posterior, expected.run_length_posterior)
        assert actual.log_evidence == expected.log_evidence
        assert actual.next_change_probability == expected.next_change_probability
    assert_array_equal(
        time_to_next_change(by_device, 12).pmf, time_to_next_change(by_run, 12).pmf
    )


def test_hazard_keeps_rising_across_a_detected_change() -> None:
    data = np.concatenate((np.zeros(15), np.full(15, 6.0)))
    hazard = WeibullHazard(_SCALE, _SHAPE)
    renewal = [
        step.next_change_probability for step in BOCD(_MODEL, hazard).detect(data)
    ]
    device = BOCD(_MODEL, hazard, clock="device", device_age=2).detect(data)
    next_change = np.array([step.next_change_probability for step in device])

    expected = np.exp(hazard.log_hazard(2 + np.arange(data.size)))
    assert_allclose(next_change, expected, rtol=1e-12)
    assert np.all(np.diff(next_change) > 0)
    # The renewal clock restarts at the shift, so its hazard falls back.
    assert renewal[15] < 0.1 * renewal[14]
    assert device[18].recent_change_probability(5) > 0.99


def test_forecast_depends_only_on_the_device_age() -> None:
    hazard = WeibullHazard(_SCALE, _SHAPE)
    steps = np.arange(1, 11)
    survival = np.vectorize(_survival)

    fresh = BOCD(_MODEL, hazard, clock="device", device_age=4)
    before = time_to_next_change(fresh, 10).pmf
    # No change can precede the first sample; sample k then follows age 4 + k - 2.
    assert before[0] == 0.0
    expected = (survival(2 + steps[1:]) - survival(3 + steps[1:])) / survival(4)
    assert_allclose(before[1:], expected, rtol=1e-12)

    forecasts = []
    for seed in (1, 2):
        detector = BOCD(_MODEL, hazard, clock="device", device_age=4)
        detector.detect(np.random.default_rng(seed).normal(0, 2, size=9))
        forecasts.append(time_to_next_change(detector, 10).pmf)
    age = 4 + 9 - 1  # Device age of the last sample.
    expected = (survival(age + steps - 1) - survival(age + steps)) / survival(age)
    for pmf in forecasts:
        assert_allclose(pmf, expected, rtol=1e-11)


@pytest.mark.parametrize("cap", [None, 5])
def test_forecast_matches_a_rollout_over_missing_samples(cap: int | None) -> None:
    detector = BOCD(
        _MODEL,
        WeibullHazard(_SCALE, _SHAPE),
        cap,
        clock="device",
        device_age=3,
        nan_policy="missing",
    )
    detector.detect(_SERIES)
    forecast = time_to_next_change(detector, 5)
    for horizon in range(1, 6):
        rollout = copy.deepcopy(detector)
        for _ in range(horizon):
            rollout.update(math.nan)
        expected = rollout.recent_change_probability(horizon)
        assert_allclose(prob_change_within(detector, horizon), expected, rtol=1e-12)
        assert_allclose(forecast.cdf[horizon - 1], expected, rtol=1e-12)


def test_cap_leaves_the_device_hazard_unchanged() -> None:
    hazard = WeibullHazard(30, 3)
    data = np.random.default_rng(8).normal(size=60)
    capped = BOCD(_MODEL, hazard, 10, clock="device", device_age=20)
    exact = BOCD(_MODEL, hazard, clock="device", device_age=20)
    # Only roundoff from summing over different state counts may differ.
    for x in data:
        assert_allclose(
            capped.update(x).next_change_probability,
            exact.update(x).next_change_probability,
            rtol=1e-14,
        )
    assert_allclose(
        time_to_next_change(capped, 15).pmf,
        time_to_next_change(exact, 15).pmf,
        rtol=1e-13,
    )


@pytest.mark.parametrize(
    ("hazard", "device_age"),
    [
        (WeibullHazard(4.0, 2.2), 0),
        (WeibullHazard(4.0, 2.2), 7),
        (ConstantHazard(6), 3),
    ],
    ids=["weibull-new", "weibull-aged", "constant"],
)
def test_device_evidence_matches_exact_online_filter(
    hazard: WeibullHazard | ConstantHazard, device_age: int
) -> None:
    data = (0.1, -0.6, math.nan, 4.0, 4.1, 3.8, -1.5, -1.3)
    model = GaussianUnknownMean(0, 4, 0.2)
    detector = BOCD(
        model, hazard, clock="device", device_age=device_age, nan_policy="missing"
    )
    for end, x in enumerate(data, start=1):
        detector.update(x)
        segments = _segment_log_likelihoods(data[:end], model)
        assert_allclose(
            _log_evidence_device(segments, hazard, device_age),
            detector.log_evidence,
            rtol=0,
            atol=1e-12,
        )


def test_device_evidence_stays_finite_at_extreme_parameters() -> None:
    data = tuple(np.random.default_rng(2).normal(size=40))
    segments = _segment_log_likelihoods(data, GaussianUnknownMean(0, 9, 0.04))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for hazard in (WeibullHazard(0.001, 100), WeibullHazard(1e6, 0.02)):
            assert math.isfinite(_log_evidence_device(segments, hazard, 10))


def _aging_device(seed: int, size: int = 600) -> NDArray[np.float64]:
    """Gaussian segments whose change points follow a power law in device age."""
    rng = np.random.default_rng(seed)
    probability = np.exp(WeibullHazard(150, 2.5).log_hazard(np.arange(size - 1)))
    segment = np.concatenate(([0], np.cumsum(rng.random(size - 1) < probability)))
    levels = rng.normal(0, 3, size=segment[-1] + 1)
    return levels[segment] + rng.normal(0, 0.2, size=size)


def test_fit_recovers_an_aging_device_and_prefers_its_clock() -> None:
    data = _aging_device(3)
    model = GaussianUnknownMean(0, 9, 0.04)
    device = fit_hazard(data, model, clock="device")
    renewal = fit_hazard(data, model)

    assert device.converged, device.message
    intervals = device.confidence_intervals()
    assert intervals is not None
    assert intervals["scale"][0] <= 150 <= intervals["scale"][1]
    assert intervals["shape"][0] <= 2.5 <= intervals["shape"][1]
    # Late changes cluster because the device is old, not because segments
    # are short-lived, so the renewal model loses several nats of evidence.
    assert device.log_evidence > renewal.log_evidence + 5


def test_invalid_clock_settings() -> None:
    hazard = WeibullHazard(_SCALE, _SHAPE)
    with pytest.raises(ValueError, match="clock must"):
        BOCD(_MODEL, hazard, clock="calendar")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device_age applies only"):
        BOCD(_MODEL, hazard, device_age=5)
    with pytest.raises(ValueError, match="initial_run_length applies only"):
        BOCD(_MODEL, hazard, 5, clock="device", initial_run_length="stationary")
    with pytest.raises(ValueError, match="device_age"):
        BOCD(_MODEL, hazard, clock="device", device_age=-1)
    with pytest.raises(TypeError, match="device_age"):
        BOCD(_MODEL, hazard, clock="device", device_age=1.5)  # type: ignore[arg-type]
    detector = BOCD(_MODEL, hazard, clock="device", device_age=4)
    assert (detector.clock, detector.device_age) == ("device", 4)
    with pytest.raises(ValueError, match="device_age applies only"):
        fit_hazard([0.0, 1.0], _MODEL, device_age=3)
    with pytest.raises(ValueError, match="initial_run_length applies only"):
        fit_hazard([0.0], _MODEL, clock="device", initial_run_length=(0.5, 0.5))
    with pytest.raises(ValueError, match="only to a stationary start"):
        fit_hazard([0.0], _MODEL, clock="device", max_run_length=5)
