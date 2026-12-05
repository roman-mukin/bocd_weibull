"""Evidence, censoring, and simulation checks for hazard estimation."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bocd_weibull import BOCPD, ConstantHazard, GaussianUnknownMean, WeibullHazard
from bocd_weibull.fit import (
    _duration_log_likelihood,
    _log_evidence,
    _log_parameter_errors,
    _segment_log_likelihoods,
    fit_hazard,
    fit_weibull_durations,
)


@pytest.mark.parametrize("hazard", [ConstantHazard(7), WeibullHazard(2.7, 1.8)])
def test_renewal_evidence_matches_exact_online_filter(
    hazard: ConstantHazard | WeibullHazard,
) -> None:
    model = GaussianUnknownMean(0, 4, 0.2)
    data = (0.1, -0.6, 0.3, 4.0, 4.1, 3.8, -1.5, -1.3)
    detector = BOCPD(model, hazard)
    for end, x in enumerate(data, start=1):
        detector.update(x)
        actual = _log_evidence(_segment_log_likelihoods(data[:end], model), hazard)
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
        _log_parameter_errors(objective, center),
        np.sqrt(np.diag(np.linalg.inv(information))),
        rtol=1e-10,
        atol=0,
    )


def _simulate_signal(seed: int, *, segments: int = 32) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    lengths = np.ceil(9.0 * rng.weibull(4.0, size=segments)).astype(int)
    levels = rng.normal(0.0, 3.0, size=segments)
    return np.repeat(levels, lengths) + rng.normal(0, 0.2, size=lengths.sum())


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
        if fit.standard_errors is None or not fit.converged:
            continue  # Count unavailable intervals as misses.
        for name, value in truth.items():
            estimate = fit.estimates[name]
            log_se = fit.standard_errors[name] / estimate
            covered[name] += abs(math.log(estimate / value)) <= 1.96 * log_se
    # Broad deterministic acceptance band for nominal 95% coverage with 50 trials.
    assert all(42 <= count <= 50 for count in covered.values()), covered


@pytest.mark.slow
def test_unlabeled_signal_fit_has_simulated_interval_coverage() -> None:
    truth = {"scale": 9.0, "shape": 4.0}
    covered = dict.fromkeys(truth, 0)
    model = GaussianUnknownMean(0, 9, 0.04)
    for seed in range(50):
        fit = fit_hazard(_simulate_signal(100 + seed, segments=25), model)
        if fit.standard_errors is None or not fit.converged:
            continue
        for name, value in truth.items():
            estimate = fit.estimates[name]
            log_se = fit.standard_errors[name] / estimate
            covered[name] += abs(math.log(estimate / value)) <= 1.96 * log_se
    # Allow for Monte Carlo variation and finite-sample Wald intervals.
    assert all(40 <= count <= 50 for count in covered.values()), covered


def test_unidentified_and_invalid_fits() -> None:
    model = GaussianUnknownMean(0, 1, 1)
    one_point = fit_hazard([0.0], model)
    assert one_point.standard_errors is None
    with pytest.raises(ValueError, match="finite observations"):
        fit_hazard([], model)
    with pytest.raises(ValueError, match="hazard must"):
        fit_hazard([0], model, "other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="observed event"):
        fit_weibull_durations([2], [False])
    with pytest.raises(ValueError, match="positive"):
        fit_weibull_durations([0])
    with pytest.raises(ValueError, match="one boolean"):
        fit_weibull_durations([1, 2], [True])
