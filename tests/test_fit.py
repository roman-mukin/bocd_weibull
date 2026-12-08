"""Evidence, censoring, and simulation checks for hazard estimation."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bocd_weibull import (
    BOCD,
    ConstantHazard,
    GaussianUnknownMean,
    NormalGamma,
    WeibullHazard,
)
from bocd_weibull.detector import InitialRunLength, _initial_log_weights
from bocd_weibull.fit import (
    _duration_log_likelihood,
    _first_segment,
    _log_evidence,
    _log_parameter_covariance,
    _segment_log_likelihoods,
    fit_hazard,
    fit_weibull_durations,
)

_DATA = (0.1, -0.6, 0.3, 4.0, 4.1, 3.8, -1.5, -1.3)


@pytest.mark.parametrize(
    ("hazard", "initial", "cap", "data"),
    [
        (ConstantHazard(7), "change", None, _DATA),
        (WeibullHazard(2.7, 1.8), "change", None, _DATA),
        (WeibullHazard(2.7, 1.8), (0.2, 0.5, 0.3), None, _DATA),
        (WeibullHazard(2.7, 1.8), "stationary", 12, _DATA),
        (WeibullHazard(2.7, 1.8), "change", None, (*_DATA[:2], math.nan, *_DATA[3:])),
    ],
    ids=["constant", "weibull", "known-age", "stationary", "missing"],
)
def test_renewal_evidence_matches_exact_online_filter(
    hazard: ConstantHazard | WeibullHazard,
    initial: InitialRunLength,
    cap: int | None,
    data: tuple[float, ...],
) -> None:
    # With the cap beyond the series length, the detector merges only initial
    # states with identical statistics, so it stays exact.
    model = GaussianUnknownMean(0, 4, 0.2)
    detector = BOCD(
        model,
        hazard,
        max_run_length=cap,
        initial_run_length=initial,
        nan_policy="missing",
    )
    ages, log_weights = _initial_log_weights(hazard, initial, cap)
    for end, x in enumerate(data, start=1):
        detector.update(x)
        first = _first_segment(hazard, ages, log_weights, end, cap)
        actual = _log_evidence(
            _segment_log_likelihoods(data[:end], model), hazard, first
        )
        assert_allclose(actual, detector.log_evidence, rtol=0, atol=1e-12)


def test_censored_likelihood_has_discrete_event_mass_and_tail() -> None:
    scale, shape = 2.3, 1.7
    complete = np.array([1, 3])
    censored = np.array([0, 4])

    def s(age: int) -> float:
        return math.exp(-((age / scale) ** shape))

    expected = math.log((s(0) - s(1)) * (s(2) - s(3)) * s(4))
    assert_allclose(
        _duration_log_likelihood(complete, censored, WeibullHazard(scale, shape)),
        expected,
        atol=1e-12,
    )


def test_observed_information_uses_full_hessian() -> None:
    information = np.array([[5.0, 2.0], [2.0, 3.0]])
    center = np.array([1.0, 2.0])

    def objective(x: NDArray[np.float64]) -> float:
        error = x - center
        return float(0.5 * error @ information @ error)

    assert_allclose(
        _log_parameter_covariance(objective, center),
        np.linalg.inv(information),
        rtol=1e-9,
        atol=1e-12,
    )


def _simulate_signal(seed: int, *, segments: int = 32) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    lengths = np.ceil(9.0 * rng.weibull(4.0, size=segments)).astype(int)
    levels = rng.normal(0.0, 3.0, size=segments)
    return np.repeat(levels, lengths) + rng.normal(0, 0.2, size=lengths.sum())


def _contains(interval: tuple[float, float], value: float) -> bool:
    return interval[0] <= value <= interval[1]


def test_weibull_fit_improves_train_evidence_and_held_out_score() -> None:
    model = GaussianUnknownMean(0, 9, 0.04)
    training = _simulate_signal(14)
    test = _simulate_signal(44)
    weibull = fit_hazard(training, model)
    constant = fit_hazard(training, model, "constant")

    assert weibull.converged, weibull.message
    assert constant.converged, constant.message
    assert weibull.standard_errors is not None
    assert constant.standard_errors is not None
    assert weibull.estimates["shape"] > 2
    assert 6 < weibull.estimates["scale"] < 12
    assert weibull.log_evidence > constant.log_evidence
    train_segments = _segment_log_likelihoods(tuple(training), model)
    constant_scale = -1 / math.log1p(-1 / constant.estimates["lam"])
    assert_allclose(
        _log_evidence(train_segments, WeibullHazard(constant_scale, 1)),
        constant.log_evidence,
        atol=1e-10,
    )
    test_segments = _segment_log_likelihoods(tuple(test), model)
    assert _log_evidence(test_segments, weibull.hazard) > _log_evidence(
        test_segments, constant.hazard
    )


def test_confidence_intervals_are_log_scale_wald_intervals() -> None:
    fit = fit_hazard(_simulate_signal(14), GaussianUnknownMean(0, 9, 0.04))
    assert fit.log_covariance is not None
    assert fit.standard_errors is not None
    intervals = fit.confidence_intervals(0.9)
    assert intervals is not None
    log_errors = np.sqrt(np.diag(fit.log_covariance))
    for (name, estimate), log_error in zip(
        fit.estimates.items(), log_errors, strict=True
    ):
        assert_allclose(fit.standard_errors[name], estimate * log_error, rtol=1e-12)
        lower, upper = intervals[name]
        assert_allclose(math.log(upper / estimate), 1.6448536269514722 * log_error)
        assert_allclose(lower * upper, estimate**2, rtol=1e-12)
    with pytest.raises(ValueError, match="level"):
        fit.confidence_intervals(1.0)

    unidentified = fit_hazard([0.0], GaussianUnknownMean(0, 1, 1))
    assert unidentified.log_covariance is None
    assert unidentified.confidence_intervals() is None


def test_normal_gamma_fit_is_stable_across_noise_priors() -> None:
    # A known noise variance four times too small once halved the fitted
    # shape with tight errors. Learning the variance per segment avoids it.
    truth = {"scale": 9.0, "shape": 4.0}
    signal = _simulate_signal(14)
    fits = [fit_hazard(signal, NormalGamma(0, 0.1, 2, beta)) for beta in (0.01, 0.16)]
    for fit in fits:
        assert fit.converged, fit.message
        intervals = fit.confidence_intervals()
        assert intervals is not None
        assert all(_contains(intervals[name], value) for name, value in truth.items())
    for name in truth:
        assert_allclose(fits[0].estimates[name], fits[1].estimates[name], rtol=0.05)


def test_stationary_start_fits_a_window_that_begins_mid_segment() -> None:
    signal = _simulate_signal(14)
    window = signal[5:]  # The first segment began before the window.
    fit = fit_hazard(
        window,
        GaussianUnknownMean(0, 9, 0.04),
        initial_run_length="stationary",
        max_run_length=40,
    )
    assert fit.converged, fit.message
    intervals = fit.confidence_intervals()
    assert intervals is not None
    assert _contains(intervals["scale"], 9.0)
    assert _contains(intervals["shape"], 4.0)


@pytest.mark.slow
def test_censored_duration_fit_has_simulated_interval_coverage() -> None:
    truth = {"scale": 12.0, "shape": 2.4}
    covered = dict.fromkeys(truth, 0)
    for seed in range(50):
        rng = np.random.default_rng(seed)
        event = np.ceil(truth["scale"] * rng.weibull(truth["shape"], size=120)).astype(
            int
        )
        cutoff = rng.integers(9, 21, size=event.size)
        fit = fit_weibull_durations(np.minimum(event, cutoff), event <= cutoff)
        intervals = fit.confidence_intervals()
        if intervals is None or not fit.converged:
            continue  # Count unavailable intervals as misses.
        for name, value in truth.items():
            covered[name] += _contains(intervals[name], value)
    # Broad deterministic acceptance band for nominal 95% coverage with 50 trials.
    assert all(42 <= count <= 50 for count in covered.values()), covered


@pytest.mark.slow
def test_unlabeled_signal_fit_has_simulated_interval_coverage() -> None:
    truth = {"scale": 9.0, "shape": 4.0}
    covered = dict.fromkeys(truth, 0)
    model = GaussianUnknownMean(0, 9, 0.04)
    for seed in range(50):
        fit = fit_hazard(_simulate_signal(100 + seed, segments=25), model)
        intervals = fit.confidence_intervals()
        if intervals is None or not fit.converged:
            continue
        for name, value in truth.items():
            covered[name] += _contains(intervals[name], value)
    # Allow for Monte Carlo variation and finite-sample Wald intervals.
    assert all(40 <= count <= 50 for count in covered.values()), covered


def test_unidentified_and_invalid_fits() -> None:
    model = GaussianUnknownMean(0, 1, 1)
    one_point = fit_hazard([0.0], model)
    assert one_point.standard_errors is None
    with pytest.raises(ValueError, match="finite observations"):
        fit_hazard([], model)
    with pytest.raises(ValueError, match="finite observations"):
        fit_hazard([0.0, math.nan], model)
    with pytest.raises(ValueError, match="finite observations"):
        fit_hazard([math.nan, math.nan], model, nan_policy="missing")
    with pytest.raises(ValueError, match="finite observations"):
        fit_hazard([0.0, math.inf], model, nan_policy="missing")
    with pytest.raises(ValueError, match="hazard must"):
        fit_hazard([0], model, "other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nan_policy"):
        fit_hazard([0], model, nan_policy="omit")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs max_run_length"):
        fit_hazard([0], model, initial_run_length="stationary")
    with pytest.raises(ValueError, match="only to a stationary start"):
        fit_hazard([0], model, max_run_length=5)
    with pytest.raises(ValueError, match="observed event"):
        fit_weibull_durations([2], [False])
    with pytest.raises(ValueError, match="positive"):
        fit_weibull_durations([0])
    with pytest.raises(ValueError, match="one boolean"):
        fit_weibull_durations([1, 2], [True])
