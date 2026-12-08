"""Independent predictive and batch-conjugacy checks."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import nbinom, norm, t

from bocd_weibull import (
    GaussianUnknownMean,
    NormalGamma,
    ObservationModel,
    PoissonGamma,
)


def _stream(model: ObservationModel, data: list[float]) -> ObservationModel:
    for x in data:
        model = model.update(x)
    return model


def test_gaussian_sequential_states_match_batch_predictives() -> None:
    data = np.array([1.0, 5.0, -2.0, 0.2])
    prior = GaussianUnknownMean(2.0, 0.7, 1.5)
    model = _stream(prior, data.tolist())
    expected = []
    for age in range(len(data) + 1):
        suffix = data[len(data) - age :]
        variance = 1.0 / (1.0 / 0.7 + age / 1.5)
        center = variance * (2.0 / 0.7 + suffix.sum() / 1.5)
        expected.append(norm.logpdf(0.5, center, math.sqrt(variance + 1.5)))
    assert_allclose(model.log_pred(0.5), expected, rtol=1e-12, atol=1e-12)
    assert_allclose(model.reset().log_pred(0.5), expected[:1], rtol=1e-12, atol=1e-12)


def test_normal_gamma_sequential_states_match_batch_predictives() -> None:
    data = np.array([1.0, 5.0, -2.0, 0.2])
    model = _stream(NormalGamma(2.0, 0.7, 1.5, 2.3), data.tolist())
    expected = []
    for age in range(len(data) + 1):
        suffix = data[len(data) - age :]
        sample_mean = float(suffix.mean()) if age else 0.0
        kappa = 0.7 + age
        center = (0.7 * 2.0 + suffix.sum()) / kappa
        alpha = 1.5 + age / 2
        beta = 2.3 + ((suffix - sample_mean) ** 2).sum() / 2
        beta += (0.7 * age / (2 * kappa)) * (sample_mean - 2.0) ** 2
        expected.append(
            t.logpdf(
                0.5, 2 * alpha, center, math.sqrt(beta * (kappa + 1) / (alpha * kappa))
            )
        )
    assert_allclose(model.log_pred(0.5), expected, rtol=1e-12, atol=1e-12)
    indices = np.array([0, 2, 4], dtype=np.intp)
    assert_allclose(
        model.select(indices).log_pred(0.5), np.array(expected)[indices], atol=1e-12
    )


def test_poisson_gamma_sequential_states_match_batch_predictives() -> None:
    data = np.array([1, 5, 0, 2])
    model = _stream(PoissonGamma(1.5, 2.3), data.tolist())
    expected = []
    for age in range(len(data) + 1):
        alpha = 1.5 + data[len(data) - age :].sum()
        beta = 2.3 + age
        expected.append(nbinom.logpmf(3, alpha, beta / (1 + beta)))
    assert_allclose(model.log_pred(3), expected, rtol=1e-12, atol=1e-12)
    mass = sum(np.exp(model.log_pred(x)) for x in range(250))
    assert_allclose(mass, np.ones(5), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "model",
    [
        GaussianUnknownMean(0.0, 1.0, 2.0),
        NormalGamma(1.0, 0.5, 0.8, 4.0),
        NormalGamma(-2.0, 5.0, 3.0, 0.1),
    ],
)
def test_continuous_predictives_integrate_to_one(model: ObservationModel) -> None:
    updated = model.update(0.5).update(1.5)
    for age in range(3):
        integral, error = quad(
            lambda x, age=age: math.exp(updated.log_pred(x)[age]), -np.inf, np.inf
        )
        assert error < 1e-7
        assert_allclose(integral, 1.0, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "model",
    [
        GaussianUnknownMean(0.0, 1.0, 2.0),
        NormalGamma(1.0, 0.5, 0.8, 4.0),
        PoissonGamma(1.5, 2.3),
    ],
)
def test_skip_ages_runs_without_changing_their_statistics(
    model: ObservationModel,
) -> None:
    grown = model.update(2).update(1)
    skipped = grown.skip()
    expected = np.concatenate((model.log_pred(3), grown.log_pred(3)))
    assert_allclose(skipped.log_pred(3), expected, rtol=0, atol=0)
    duplicated = model.select(np.zeros(3, dtype=np.intp))
    assert_allclose(duplicated.log_pred(3), np.repeat(model.log_pred(3), 3))


def test_model_validation_and_immutability() -> None:
    with pytest.raises(ValueError, match="variance"):
        GaussianUnknownMean(0, 1, 0)
    with pytest.raises(ValueError, match="kappa"):
        NormalGamma(0, 0, 1, 1)
    with pytest.raises(ValueError, match="beta"):
        PoissonGamma(1, math.inf)
    prior = PoissonGamma(1, 2)
    for x in (-1.0, 0.5, math.nan, math.inf):
        with pytest.raises(ValueError):
            prior.update(x)
        with pytest.raises(ValueError):
            prior.log_pred(x)
    assert prior.update(2).update(3).log_pred(1).size == 3
    assert prior.log_pred(1).size == 1


def test_poisson_zero_count_log_mass_stays_negative_at_a_large_gamma_rate() -> None:
    prior = PoissonGamma(1.5, 1e300)
    expected = -1.5 * math.log1p(1e-300)
    assert_allclose(prior.log_pred(0), [expected], rtol=1e-13, atol=0)
    assert prior.log_pred(0)[0] < 0


def test_gaussian_models_with_tiny_variance_and_extreme_residual() -> None:
    prior = GaussianUnknownMean(0.0, 1e-300, 1e-300)
    assert np.isfinite(prior.update(0.0).log_pred(0.0)).all()
    student = NormalGamma(-1e308, 1.0, 2.0, 1e-300)
    assert np.isfinite(student.log_pred(1e308)).all()
    assert np.isfinite(student.update(1e308).log_pred(0.0)).all()
