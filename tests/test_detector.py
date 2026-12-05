"""Run-length inference checks against independent segmentation enumeration."""

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray
from scipy.stats import multivariate_normal

from bocd_weibull import BOCPD, ConstantHazard, GaussianUnknownMean, WeibullHazard, bocd


def _enumerate_segmentations(
    data: NDArray[np.float64], scale: float, shape: float
) -> tuple[NDArray[np.float64], float, float]:
    """Integrate each segment en bloc, including both terminal possibilities."""
    terminal = np.zeros(data.size + 1)
    previous_change = 0.0
    for boundaries in itertools.product((False, True), repeat=data.size):
        weight = 1.0
        start = 0
        for end, boundary in enumerate(boundaries, start=1):
            if not boundary and end < data.size:
                continue
            length = end - start
            covariance = np.eye(length) * 0.6 + 1.4
            weight *= float(multivariate_normal.pdf(data[start:end], cov=covariance))
            survival = math.exp(-((length / scale) ** shape))
            weight *= (
                math.exp(-(((length - 1) / scale) ** shape)) - survival
                if boundary
                else survival
            )
            if boundary:
                start = end
        terminal[data.size - start] += weight
        if len(boundaries) > 1 and boundaries[-2]:
            previous_change += weight
    evidence = terminal.sum()
    return terminal / evidence, math.log(evidence), previous_change / evidence


def test_detector_matches_all_segmentations() -> None:
    data = np.array([-0.5, 0.1, 0.2, -0.1, 3.0, 2.9, 2.5, -0.3])
    scale, shape = 3.4, 1.8
    detector = BOCPD(GaussianUnknownMean(0, 1.4, 0.6), WeibullHazard(scale, shape))

    for end, x in enumerate(data, start=1):
        result = detector.update(x)
        expected, log_evidence, previous = _enumerate_segmentations(
            data[:end], scale, shape
        )
        assert_allclose(result.run_length_posterior, expected, rtol=1e-11, atol=1e-13)
        assert_allclose(result.log_evidence, log_evidence, rtol=0, atol=1e-11)
        assert_allclose(
            result.expected_run_length, expected @ np.arange(end + 1), atol=1e-12
        )
        assert result.map_run_length == np.argmax(expected)
        if end > 1:
            assert_allclose(result.previous_change_probability, previous, atol=1e-12)
        else:
            assert result.previous_change_probability is None


@pytest.mark.parametrize("cap,threshold", [(None, None), (7, 0.04), (None, 0.04)])
def test_online_and_batch_agree_and_normalize(
    cap: int | None, threshold: float | None
) -> None:
    data = np.random.default_rng(64).normal(size=50)
    model = GaussianUnknownMean(0, 2.0, 0.5)
    hazard = WeibullHazard(10.0, 1.4)
    online = bocd(model, hazard, cap, threshold)
    batch = BOCPD(model, hazard, cap, threshold)
    batch.update(100.0)

    for x, result in zip(data, batch.detect(iter(data)), strict=True):
        step = online.update(x)
        assert_array_equal(step.run_length_posterior, result.run_length_posterior)
        assert_allclose(result.run_length_posterior.sum(), 1.0, rtol=0, atol=1e-12)
        assert np.all(result.run_length_posterior >= 0)
        assert result.log_evidence == step.log_evidence
        assert result.change_probability == step.change_probability
        assert result.previous_change_probability == step.previous_change_probability

    assert batch.log_evidence == online.log_evidence
    batch.reset()
    assert_array_equal(batch.run_length_posterior, [1.0])
    assert batch.log_evidence == 0.0
    assert batch.detect([]) == []


def test_shape_one_matches_constant_end_to_end() -> None:
    model = GaussianUnknownMean(0, 3, 0.7)
    scale = 12.0
    prob = -math.expm1(-1.0 / scale)
    data = np.random.default_rng(91).normal(size=50)
    a = BOCPD(model, ConstantHazard(1.0 / prob)).detect(data)
    b = BOCPD(model, WeibullHazard(scale, shape=1.0)).detect(data)
    for constant, weibull in zip(a, b, strict=True):
        assert_allclose(
            weibull.run_length_posterior, constant.run_length_posterior, atol=1e-10
        )
        assert_allclose(weibull.log_evidence, constant.log_evidence, atol=1e-10)
        assert_allclose(constant.change_probability, prob, rtol=0, atol=1e-14)


def test_pruning_tracks_discarded_mass_and_preserves_snapshot() -> None:
    model = GaussianUnknownMean(0, 1, 1)
    hazard = ConstantHazard(4)
    detector = BOCPD(model, hazard, max_run_length=0, prune_threshold=0.9)
    step = detector.update(0)
    assert_array_equal(step.run_length_posterior, [1.0])
    assert_allclose(step.discarded_mass, 0.75, rtol=0, atol=1e-14)
    assert_allclose(step.log_evidence, -0.5 * math.log(4 * math.pi), rtol=0, atol=1e-14)
    assert detector.update(1).log_evidence < step.log_evidence

    certain = BOCPD(model, ConstantHazard(1))
    assert_array_equal(certain.update(0).run_length_posterior, [1.0])
    uncapped = BOCPD(model, hazard)
    first = uncapped.update(0)
    uncapped.update(2)
    assert_allclose(first.run_length_posterior, [0.25, 0.75])


def test_synthetic_mean_shifts_and_stationary_false_alarms() -> None:
    rng = np.random.default_rng(812)
    detector = BOCPD(
        GaussianUnknownMean(0, 9, 0.09), ConstantHazard(45), max_run_length=200
    )
    changed = np.repeat([0.0, 3.0, -3.0, 1.5], 50) + rng.normal(0, 0.3, size=200)
    stationary = rng.normal(0, 0.3, size=400)

    def alerts(data: NDArray[np.float64]) -> list[int]:
        return [
            i
            for i, step in enumerate(detector.detect(data))
            if (step.previous_change_probability or 0) > 0.6
        ]

    detected = alerts(changed)
    matches = 0
    unmatched = {50, 100, 150}
    for alarm in detected:
        candidates = sorted((abs(point - alarm), point) for point in unmatched)
        if candidates and candidates[0][0] <= 2:
            unmatched.remove(candidates[0][1])
            matches += 1
    assert matches == 3, detected
    assert matches / len(detected) >= 0.75
    assert len(alerts(stationary)) / (len(stationary) - 1) < 0.02


@pytest.mark.slow
def test_capped_long_stream_stays_finite_and_bounded() -> None:
    detector = BOCPD(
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
    with pytest.raises(ValueError, match="max_run_length"):
        BOCPD(model, hazard, max_run_length=-1)
    with pytest.raises(ValueError, match="prune_threshold"):
        BOCPD(model, hazard, prune_threshold=math.nan)
    detector = BOCPD(model, hazard)
    first = detector.update(0.0)
    with pytest.raises(ValueError, match="finite"):
        detector.update(math.nan)
    assert_array_equal(detector.run_length_posterior, first.run_length_posterior)


def test_seeded_change_probability_regression() -> None:
    fixture = np.loadtxt(
        Path(__file__).parent / "data" / "seeded_posterior.csv", delimiter=","
    )
    data = np.random.default_rng(731).normal(size=8) + np.repeat([0.0, 2.5], 4)
    detector = BOCPD(GaussianUnknownMean(0, 1.4, 0.6), WeibullHazard(3.4, 1.8))
    actual = [step.change_probability for step in detector.detect(data)]
    assert_allclose(actual, fixture, rtol=0, atol=1e-12)
