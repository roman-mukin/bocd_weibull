"""Run-length inference checks against independent segmentation enumeration."""

import itertools
import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray
from scipy.stats import multivariate_normal

from bocd_weibull import (
    BOCD,
    ConstantHazard,
    GaussianUnknownMean,
    NormalGamma,
    StepResult,
    WeibullHazard,
    prob_change_within,
)

_PRIOR_VARIANCE = 1.4
_NOISE_VARIANCE = 0.6


def _segment_likelihood(values: NDArray[np.float64]) -> float:
    """Marginal density of a segment's observed values, integrating its mean."""
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return 1.0
    covariance = np.eye(observed.size) * _NOISE_VARIANCE + _PRIOR_VARIANCE
    return float(multivariate_normal.pdf(observed, cov=covariance))


def _enumerate_segmentations(
    data: NDArray[np.float64],
    scale: float,
    shape: float,
    initial: tuple[float, ...] = (1.0,),
) -> tuple[NDArray[np.float64], float, float, NDArray[np.float64]]:
    """Integrate each segment en bloc over every placement of change points.

    The first sample has run length ``r`` with probability ``initial[r]`` and
    the last segment is right-censored. Returns the posterior of the current
    run length, the log evidence, the probability that the next sample starts
    a segment, and the posterior of the start of a segment that began inside
    the data.
    """

    def survival(age: int) -> float:
        return math.exp(-((age / scale) ** shape))

    size = data.size
    run_length = np.zeros(len(initial) + size - 1)
    segment_start = np.zeros(size)
    evidence = next_change = 0.0
    for boundaries in itertools.product((False, True), repeat=size - 1):
        starts = [0] + [i + 1 for i, boundary in enumerate(boundaries) if boundary]
        ends = [*starts[1:], size]
        weight = math.prod(
            _segment_likelihood(data[s:e]) for s, e in zip(starts, ends, strict=True)
        )
        for s, e in zip(starts[1:], ends[1:], strict=True):
            length = e - s
            ended = e < size
            weight *= survival(length - 1) - survival(length) if ended else 1.0
            weight *= 1.0 if ended else survival(length - 1)
        for age, probability in enumerate(initial):
            lived = age + ends[0]
            if len(starts) == 1:
                factor = survival(lived - 1) / survival(age)
                current = lived - 1
            else:
                factor = (survival(lived - 1) - survival(lived)) / survival(age)
                current = size - starts[-1] - 1
            joint = weight * probability * factor
            run_length[current] += joint
            evidence += joint
            next_change += joint * (1 - survival(current + 1) / survival(current))
            if len(starts) > 1:
                segment_start[starts[-1]] += joint
    return (
        run_length / evidence,
        math.log(evidence),
        next_change / evidence,
        segment_start / evidence,
    )


_SERIES = np.array([-0.5, 0.1, 0.2, -0.1, 3.0, 2.9, 2.5, -0.3])


@pytest.mark.parametrize(
    ("data", "initial"),
    [
        (_SERIES, (1.0,)),
        (_SERIES, (0.2, 0.5, 0.3)),
        (np.where(np.isin(np.arange(8), [2, 5]), np.nan, _SERIES), (1.0,)),
        (np.where(np.arange(8) == 0, np.nan, _SERIES), (0.5, 0.5)),
    ],
    ids=["change-start", "known-age-start", "missing", "missing-first"],
)
def test_detector_matches_all_segmentations(
    data: NDArray[np.float64], initial: tuple[float, ...]
) -> None:
    scale, shape = 3.4, 1.8
    detector = BOCD(
        GaussianUnknownMean(0, _PRIOR_VARIANCE, _NOISE_VARIANCE),
        WeibullHazard(scale, shape),
        initial_run_length=initial,
        nan_policy="missing",
    )

    for end, x in enumerate(data, start=1):
        result = detector.update(x)
        posterior, log_evidence, next_change, start = _enumerate_segmentations(
            data[:end], scale, shape, initial
        )
        assert_allclose(result.run_length_posterior, posterior, rtol=1e-11, atol=1e-13)
        assert_allclose(result.log_evidence, log_evidence, rtol=0, atol=1e-11)
        assert_allclose(result.next_change_probability, next_change, atol=1e-12)
        assert_allclose(
            result.expected_run_length,
            posterior @ np.arange(posterior.size),
            atol=1e-11,
        )
        assert result.map_run_length == np.argmax(posterior)
        assert result.n_steps == end
        for window in range(1, end + 2):
            expected = start[max(1, end - window) :].sum()
            assert_allclose(
                result.recent_change_probability(window), expected, atol=1e-12
            )
            assert_allclose(
                detector.recent_change_probability(window), expected, atol=1e-12
            )
        # A segment that began at index 1 or later implies a change since the start.
        since_start = start[1:].sum()
        assert_allclose(
            result.change_since_start_probability(), since_start, atol=1e-12
        )
        assert_allclose(
            detector.change_since_start_probability(), since_start, atol=1e-12
        )


@pytest.mark.parametrize("cap,threshold", [(None, None), (7, 0.04), (None, 0.04)])
def test_online_and_batch_agree_and_normalize(
    cap: int | None, threshold: float | None
) -> None:
    data = np.random.default_rng(64).normal(size=50)
    model = GaussianUnknownMean(0, 2.0, 0.5)
    hazard = WeibullHazard(10.0, 1.4)
    online = BOCD(model, hazard, cap, threshold)
    batch = BOCD(model, hazard, cap, threshold)
    batch.update(100.0)

    for x, result in zip(data, batch.detect(iter(data)), strict=True):
        step = online.update(x)
        assert_array_equal(step.run_length_posterior, result.run_length_posterior)
        assert_allclose(result.run_length_posterior.sum(), 1.0, rtol=0, atol=1e-12)
        assert np.all(result.run_length_posterior >= 0)
        assert result.log_evidence == step.log_evidence
        assert result.next_change_probability == step.next_change_probability
        assert_allclose(
            result.recent_change_probability(5),
            online.recent_change_probability(5),
            rtol=0,
            atol=1e-15,
        )
        if cap is not None:
            assert result.run_length_posterior.size <= cap + 1

    assert batch.log_evidence == online.log_evidence
    batch.reset()
    assert batch.run_length_posterior.size == 0
    assert batch.n_steps == 0
    assert batch.log_evidence == 0.0
    assert batch.next_change_probability == 0.0
    assert batch.recent_change_probability(3) == 0.0
    assert batch.change_since_start_probability() == 0.0
    with pytest.raises(ValueError, match="no time steps"):
        _ = batch.map_run_length
    assert batch.detect([]) == []


def test_shape_one_matches_constant_end_to_end() -> None:
    model = GaussianUnknownMean(0, 3, 0.7)
    scale = 12.0
    prob = -math.expm1(-1.0 / scale)
    data = np.random.default_rng(91).normal(size=50)
    a = BOCD(model, ConstantHazard(1.0 / prob)).detect(data)
    b = BOCD(model, WeibullHazard(scale, shape=1.0)).detect(data)
    for constant, weibull in zip(a, b, strict=True):
        assert_allclose(
            weibull.run_length_posterior, constant.run_length_posterior, atol=1e-10
        )
        assert_allclose(weibull.log_evidence, constant.log_evidence, atol=1e-10)
        assert_allclose(constant.next_change_probability, prob, rtol=0, atol=1e-14)


def test_pruning_reports_discarded_predictive_mass() -> None:
    model = GaussianUnknownMean(0, 1, 1)
    exact = BOCD(model, ConstantHazard(4))
    pruned = BOCD(model, ConstantHazard(4), prune_threshold=0.3)
    first = pruned.update(0.0)
    assert_array_equal(first.run_length_posterior, [1.0])
    assert first.discarded_mass == 0.0
    assert_allclose(
        first.log_evidence, -0.5 * math.log(4 * math.pi), rtol=0, atol=1e-14
    )

    exact.update(0.0)
    posterior = exact.update(0.1).run_length_posterior
    second = pruned.update(0.1)
    # The next sample starts a run with the hazard; age r + 1 continues run r.
    predictive = np.concatenate(([0.25], 0.75 * posterior))
    kept = predictive >= 0.3
    kept[[0, int(np.argmax(predictive))]] = True
    assert not kept.all()
    assert_allclose(second.discarded_mass, predictive[~kept].sum(), rtol=1e-12)

    third = pruned.update(0.2).run_length_posterior
    dropped = np.flatnonzero(~kept)
    assert_array_equal(third[dropped[dropped < third.size]], 0.0)
    assert_allclose(third.sum(), 1.0, rtol=0, atol=1e-14)

    certain = BOCD(model, ConstantHazard(1))
    assert_array_equal(certain.update(0).run_length_posterior, [1.0])
    assert certain.next_change_probability == 1.0


def test_age_cap_merges_overflow_instead_of_dropping_the_leading_run() -> None:
    # Regression: a hard cap once discarded 97% of the mass when the stable
    # run reached it, so the most probable run length fell from 100 to 4.
    data = np.random.default_rng(2).normal(0, 1, size=2000)
    model, hazard = GaussianUnknownMean(0, 4, 1), ConstantHazard(1000)
    capped = BOCD(model, hazard, max_run_length=100).detect(data)
    exact = BOCD(model, hazard).detect(data)

    for approximate, reference in zip(capped, exact, strict=True):
        assert approximate.discarded_mass == 0.0
        assert approximate.run_length_posterior.size <= 101
        assert_allclose(
            approximate.run_length_posterior[:100].sum(),
            reference.run_length_posterior[:100].sum(),
            rtol=0,
            atol=1e-2,
        )
        truncated = np.minimum(np.arange(reference.run_length_posterior.size), 100)
        assert (
            abs(
                approximate.expected_run_length
                - truncated @ reference.run_length_posterior
            )
            < 0.5
        )
    assert capped[100].map_run_length == 100
    assert capped[99].expected_run_length - capped[100].expected_run_length < 1
    assert abs(capped[-1].log_evidence - exact[-1].log_evidence) < 0.5


def _alarms(history: list[StepResult], window: int, threshold: float) -> list[int]:
    """Estimated segment starts at each upward crossing of the threshold."""
    starts = []
    previous = 0.0
    for index, step in enumerate(history):
        probability = step.recent_change_probability(window)
        if probability > threshold >= previous:
            age = int(np.argmax(step.run_length_posterior[:window]))
            starts.append(index - age)
        previous = probability
    return starts


def test_synthetic_mean_shifts_and_stationary_false_alarms() -> None:
    rng = np.random.default_rng(812)
    detector = BOCD(
        GaussianUnknownMean(0, 9, 0.09), ConstantHazard(45), max_run_length=200
    )
    changed = np.repeat([0.0, 3.0, -3.0, 1.5], 50) + rng.normal(0, 0.3, size=200)
    stationary = rng.normal(0, 0.3, size=400)

    detected = _alarms(detector.detect(changed), window=10, threshold=0.9)
    matches = 0
    unmatched = {50, 100, 150}
    for alarm in detected:
        candidates = sorted((abs(point - alarm), point) for point in unmatched)
        if candidates and candidates[0][0] <= 2:
            unmatched.remove(candidates[0][1])
            matches += 1
    assert matches == 3, detected
    assert matches / len(detected) >= 0.75
    assert len(_alarms(detector.detect(stationary), window=10, threshold=0.9)) <= 1


def test_windowed_alert_detects_moderate_shifts_that_lag_zero_misses() -> None:
    # Regression: the single-sample score never exceeded 0.1 after a
    # 1.5-sigma shift, while a window accumulates evidence within a few samples.
    model, hazard = GaussianUnknownMean(0, 4, 1), ConstantHazard(200)
    delays = []
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0, 1, 300)
        history = BOCD(model, hazard, max_run_length=300).detect(
            np.r_[np.zeros(200), np.full(100, 1.5)] + noise
        )
        lag_zero = [step.recent_change_probability(1) for step in history]
        windowed = [step.recent_change_probability(20) for step in history]
        assert max(lag_zero) < 0.5
        crossing = next((t for t in range(200, 300) if windowed[t] > 0.9), None)
        delays.append(math.inf if crossing is None else crossing - 200)
    assert sum(math.isfinite(delay) for delay in delays) >= 16, delays
    assert np.median(delays) <= 10, delays

    null = np.random.default_rng(11).normal(0, 1, 5000)
    history = BOCD(model, hazard, max_run_length=300).detect(null)
    assert len(_alarms(history, window=20, threshold=0.9)) <= 2


def test_evidence_penalizes_a_wear_out_hazard_on_stable_data() -> None:
    # A rising hazard keeps expecting changes on stable data. The run-length
    # posterior and forecasts follow that prior, but the evidence exposes it.
    data = np.random.default_rng(1).normal(0, 1, size=1000)
    model = NormalGamma(0, 0.1, 2, 2)
    constant = BOCD(model, ConstantHazard(45.3))
    wear_out = BOCD(model, WeibullHazard(50, 4))
    constant.detect(data)
    wear_out.detect(data)

    assert constant.log_evidence - wear_out.log_evidence > 20
    assert prob_change_within(wear_out, 10) > prob_change_within(constant, 10)


def test_stationary_start_is_the_capped_renewal_equilibrium() -> None:
    cap, hazard = 5, ConstantHazard(4)
    detector = BOCD(
        GaussianUnknownMean(0, 1, 1),
        hazard,
        max_run_length=cap,
        initial_run_length="stationary",
        nan_policy="missing",
    )
    # Geometric ages with the tail beyond the cap collected in its bin.
    equilibrium = np.r_[0.25 * 0.75 ** np.arange(cap), 0.75**cap]
    step = detector.update(0.3)
    assert_allclose(step.run_length_posterior, equilibrium, rtol=1e-13, atol=0)
    for _ in range(4):
        step = detector.update(math.nan)
        assert_allclose(step.run_length_posterior, equilibrium, rtol=1e-12, atol=0)

    weibull = WeibullHazard(10, 2)
    detector = BOCD(
        GaussianUnknownMean(0, 1, 1),
        weibull,
        max_run_length=30,
        initial_run_length="stationary",
    )
    step = detector.update(0.3)
    ages = np.arange(31)
    weights = np.exp(-((ages / 10) ** 2))
    weights[-1] /= -math.expm1(-((31 / 10) ** 2 - (30 / 10) ** 2))
    assert_allclose(step.run_length_posterior, weights / weights.sum(), rtol=1e-12)
    # Stationarity: the next sample starts a run as often as the current one.
    assert_allclose(
        step.next_change_probability, step.run_length_posterior[0], rtol=1e-12
    )


@pytest.mark.slow
def test_capped_long_stream_stays_finite_and_bounded() -> None:
    detector = BOCD(
        GaussianUnknownMean(0, 1, 1e-12), ConstantHazard(15), max_run_length=24
    )
    for i in range(100_000):
        step = detector.update(1e6 if i == 500 else 0.0)
        assert step.run_length_posterior.size <= 25
        assert np.isfinite(step.run_length_posterior).all()
        assert math.isfinite(step.log_evidence)


def test_invalid_detector_settings_and_failed_update() -> None:
    model = GaussianUnknownMean(0, 1, 1)
    hazard = ConstantHazard(10)
    for cap in (-1, 0):
        with pytest.raises(ValueError, match="max_run_length"):
            BOCD(model, hazard, max_run_length=cap)
    with pytest.raises(TypeError, match="max_run_length"):
        BOCD(model, hazard, max_run_length=True)
    with pytest.raises(ValueError, match="prune_threshold"):
        BOCD(model, hazard, prune_threshold=math.nan)
    with pytest.raises(ValueError, match="nan_policy"):
        BOCD(model, hazard, nan_policy="omit")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs max_run_length"):
        BOCD(model, hazard, initial_run_length="stationary")
    with pytest.raises(ValueError, match="initial_run_length must be"):
        BOCD(model, hazard, initial_run_length="unknown")  # type: ignore[arg-type]
    for invalid in ([], [[1.0]], [0.5, -0.5, 1.0], [0.5, 0.4], [math.nan, 1.0]):
        with pytest.raises(ValueError, match="initial_run_length"):
            BOCD(model, hazard, initial_run_length=invalid)
    with pytest.raises(ValueError, match="beyond max_run_length"):
        BOCD(model, hazard, max_run_length=1, initial_run_length=[0.2, 0.3, 0.5])

    detector = BOCD(model, hazard, max_run_length=5)
    first = detector.update(0.0)
    with pytest.raises(ValueError, match="finite"):
        detector.update(math.nan)
    assert_array_equal(detector.run_length_posterior, first.run_length_posterior)
    with pytest.raises(ValueError, match="window"):
        detector.recent_change_probability(0)
    with pytest.raises(ValueError, match="window"):
        first.recent_change_probability(6)


def test_seeded_change_probability_regression() -> None:
    fixture = np.loadtxt(
        Path(__file__).parent / "data" / "seeded_posterior.csv", delimiter=","
    )
    data = np.random.default_rng(731).normal(size=8) + np.repeat([0.0, 2.5], 4)
    detector = BOCD(GaussianUnknownMean(0, 1.4, 0.6), WeibullHazard(3.4, 1.8))
    actual = [step.next_change_probability for step in detector.detect(data)]
    assert_allclose(actual, fixture, rtol=0, atol=1e-12)


def _weibull_survival(age: float) -> float:
    return math.exp(-((age / 6.0) ** 2.5))


@pytest.mark.parametrize(
    ("hazard", "clock", "device_age", "survival"),
    [
        (ConstantHazard(7.0), "run_length", 0, lambda age: (6 / 7) ** age),
        (WeibullHazard(6.0, 2.5), "run_length", 0, _weibull_survival),
        (WeibullHazard(6.0, 2.5), "device", 4, _weibull_survival),
    ],
    ids=["constant", "weibull-run-length", "weibull-device"],
)
def test_change_since_start_without_data_is_the_prior_probability(
    hazard: ConstantHazard | WeibullHazard,
    clock: Literal["run_length", "device"],
    device_age: int,
    survival: Callable[[float], float],
) -> None:
    # Missing samples add no likelihood, so the posterior stays the prior. The
    # first segment then survives t - 1 transitions with probability
    # S(a + t - 1) / S(a), where a is the hazard age at the first sample.
    detector = BOCD(
        GaussianUnknownMean(0, 1, 1),
        hazard,
        nan_policy="missing",
        clock=clock,
        device_age=device_age,
    )
    for t in range(1, 16):
        step = detector.update(math.nan)
        expected = 1 - survival(device_age + t - 1) / survival(device_age)
        assert_allclose(step.change_since_start_probability(), expected, rtol=1e-12)


def test_change_since_start_is_exact_up_to_the_cap() -> None:
    data = np.random.default_rng(5).normal(size=12)
    model, hazard = GaussianUnknownMean(0, 2.0, 0.5), WeibullHazard(10.0, 1.4)
    capped, full = BOCD(model, hazard, max_run_length=6), BOCD(model, hazard)
    assert capped.change_since_start_probability() == 0.0
    for t, x in enumerate(data, start=1):
        step, reference = capped.update(x), full.update(x)
        if t == 1:
            assert step.change_since_start_probability() == 0.0
        if t - 1 <= 6:
            # The last bin holds only the first segment until it passes the cap.
            assert_allclose(
                step.change_since_start_probability(),
                reference.change_since_start_probability(),
                rtol=1e-12,
            )
            assert capped.change_since_start_probability() == (
                step.change_since_start_probability()
            )
        else:
            with pytest.raises(ValueError, match="max_run_length"):
                capped.change_since_start_probability()
            with pytest.raises(ValueError, match="max_run_length"):
                step.change_since_start_probability()
    assert full.change_since_start_probability() > 0.0
    capped.reset()
    assert capped.change_since_start_probability() == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_change_since_start_catches_a_drift_that_a_short_window_misses(
    seed: int,
) -> None:
    # The mean drifts by 0.01 noise standard deviations per sample after
    # sample 400. The detector needs tens of samples to become confident, by
    # which time the start of the drift has left a ten-sample window.
    rng = np.random.default_rng(seed)
    mean = np.concatenate((np.zeros(400), 0.01 * np.arange(300)))
    detector = BOCD(GaussianUnknownMean(0, 9, 1), ConstantHazard(500))
    history = detector.detect(mean + rng.normal(size=mean.size))
    windowed = [step.recent_change_probability(10) for step in history]
    since_start = np.array([step.change_since_start_probability() for step in history])
    assert max(windowed) < 0.9
    assert since_start[:400].max() < 0.99
    alarm = int(np.argmax(since_start > 0.99))
    assert 400 < alarm < 600
