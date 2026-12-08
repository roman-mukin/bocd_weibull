"""Conjugate observation models with one posterior per run length."""

import math
from copy import copy
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.special import betaln  # type: ignore[import-untyped]

_FloatArray = NDArray[np.float64]
_Indices = NDArray[np.intp]
_Model = TypeVar("_Model", bound="_ConjugateModel")
_LOG_TWO = math.log(2.0)
_LOG_TWO_PI = math.log(2.0 * math.pi)


class ObservationModel(Protocol):
    """Predictive state aligned with a vector of run-length hypotheses."""

    def log_pred(self, x: float) -> _FloatArray:
        """Return the predictive log density or log mass for each state."""
        ...

    def update(self, x: float) -> "ObservationModel":
        """Return a new state with the prior first and the grown runs after it."""
        ...

    def skip(self) -> "ObservationModel":
        """Return a new state with the prior first and the runs unchanged after it.

        This advances time over a missing sample: every run ages by one
        step, but no sufficient statistic changes.
        """
        ...

    def reset(self) -> "ObservationModel":
        """Return the prior as a single state."""
        ...

    def select(self, indices: _Indices) -> "ObservationModel":
        """Return a new state retaining the supplied positions in order.

        Positions may repeat. A repeated position duplicates that state.
        """
        ...


class _ConjugateModel:
    """Shared storage for the conjugate models.

    ``_state`` holds one array per posterior parameter, with one entry per
    run-length state; entry zero is the prior. The models are frozen
    dataclasses, so every update returns a copy with a new ``_state``.
    """

    _prior: tuple[float, ...]
    _state: tuple[_FloatArray, ...]

    def _initialize(self, *prior: float) -> None:
        object.__setattr__(self, "_prior", prior)
        object.__setattr__(
            self, "_state", tuple(np.array([p], dtype=np.float64) for p in prior)
        )

    def _with_state(self: _Model, state: tuple[_FloatArray, ...]) -> _Model:  # noqa: PYI019
        result = copy(self)
        object.__setattr__(result, "_state", state)
        return result

    def _grow(self: _Model, *updated: _FloatArray) -> _Model:  # noqa: PYI019
        """Return a copy whose states are the prior followed by ``updated``."""
        if any(not np.all(np.isfinite(values)) for values in updated):
            raise FloatingPointError(
                "observation update exceeds the model's numerical range"
            )
        return self._with_state(
            tuple(
                np.concatenate(([prior], values))
                for prior, values in zip(self._prior, updated, strict=True)
            )
        )

    def skip(self: _Model) -> _Model:  # noqa: PYI019
        """Return a new model that ages every run without an observation."""
        return self._grow(*self._state)

    def reset(self: _Model) -> _Model:  # noqa: PYI019
        """Return a new model with just the prior state."""
        return self._with_state(
            tuple(np.array([p], dtype=np.float64) for p in self._prior)
        )

    def select(self: _Model, indices: _Indices) -> _Model:  # noqa: PYI019
        """Return a new model with only the selected state positions."""
        return self._with_state(tuple(values[indices] for values in self._state))


@dataclass(frozen=True)
class GaussianUnknownMean(_ConjugateModel):
    """Gaussian observations with known variance and a Gaussian prior on the mean.

    Parameters
    ----------
    mu0 : float
        Prior mean.
    prior_variance : float
        Positive variance of the prior on the mean.
    observation_variance : float
        Positive known observation variance.

    References
    ----------
    Murphy (2007), *Conjugate Bayesian Analysis of the Gaussian Distribution*,
    section 2, equations (19)–(20) for the posterior and (36) for prediction.
    """

    mu0: float
    prior_variance: float
    observation_variance: float

    def __post_init__(self) -> None:
        _positive(self.observation_variance, "observation_variance")
        self._initialize(
            _finite(self.mu0, "mu0"),
            math.log(_positive(self.prior_variance, "prior_variance")),
        )

    def log_pred(self, x: float) -> _FloatArray:
        """Evaluate the Gaussian predictive density in log space."""
        # The predictive is N(mean, v + n), with v the posterior variance of
        # the mean and n the observation variance.
        value = _finite(x, "x")
        mean, log_variance = self._state
        log_pred_variance = np.logaddexp(
            log_variance, math.log(self.observation_variance)
        )
        with np.errstate(over="ignore", under="ignore"):
            squared_error = np.exp(
                2 * _log_abs_difference(value, mean) - log_pred_variance
            )
        return np.asarray(-0.5 * (_LOG_TWO_PI + log_pred_variance + squared_error))

    def update(self, x: float) -> "GaussianUnknownMean":
        """Advance each Gaussian posterior and prepend the prior."""
        value = _finite(x, "x")
        mean, log_variance = self._state
        log_noise = math.log(self.observation_variance)
        # With v the variance of the mean and n the noise variance, the new
        # mean is (n * mean + v * x) / (v + n) and the new variance is
        # v * n / (v + n). The weights v / (v + n) and n / (v + n) come from
        # the log variances, so extreme variances neither overflow nor round
        # the smaller weight to zero.
        log_gain = -np.logaddexp(0, log_noise - log_variance)
        log_old_weight = -np.logaddexp(0, log_variance - log_noise)
        return self._grow(
            np.exp(log_old_weight) * mean + np.exp(log_gain) * value,
            log_noise + log_gain,
        )


@dataclass(frozen=True)
class NormalGamma(_ConjugateModel):
    """Gaussian observations with unknown mean and precision.

    Parameters
    ----------
    mu0 : float
        Prior location.
    kappa : float
        Positive prior weight for the mean. Conditional on the precision
        tau, the mean has variance ``1 / (kappa * tau)``.
    alpha : float
        Positive shape of the gamma prior on the precision.
    beta : float
        Positive rate of the gamma prior on the precision.

    Notes
    -----
    The predictive is Student-t with ``df = 2 * alpha`` and squared scale
    ``beta * (kappa + 1) / (alpha * kappa)``. The rate is stored in log space.

    References
    ----------
    Murphy (2007), *Conjugate Bayesian Analysis of the Gaussian Distribution*,
    section 3, equations (86)–(89) for the posterior and (100) for prediction.
    """

    mu0: float
    kappa: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        self._initialize(
            _finite(self.mu0, "mu0"),
            _positive(self.kappa, "kappa"),
            _positive(self.alpha, "alpha"),
            math.log(_positive(self.beta, "beta")),
        )

    def log_pred(self, x: float) -> _FloatArray:
        """Evaluate the Student-t predictive density in log space."""
        value = _finite(x, "x")
        mean, kappa, alpha, log_beta = self._state
        log_kappa = np.log(kappa)
        log_alpha = np.log(alpha)
        log_scale_sq = log_beta + np.logaddexp(0, -log_kappa) - log_alpha
        log_df = _LOG_TWO + log_alpha
        log_squared_error = 2 * _log_abs_difference(value, mean)
        log_kernel = np.logaddexp(0, log_squared_error - log_scale_sq - log_df)
        return np.asarray(
            -betaln(alpha, 0.5)
            - 0.5 * (log_df + log_scale_sq)
            - (alpha + 0.5) * log_kernel
        )

    def update(self, x: float) -> "NormalGamma":
        """Advance each Normal-Gamma posterior and prepend the prior."""
        value = _finite(x, "x")
        mean, kappa, alpha, log_beta = self._state
        # kappa' = kappa + 1, alpha' = alpha + 1/2,
        # mean' = (kappa * mean + x) / kappa', and
        # beta' = beta + kappa * (x - mean)**2 / (2 * kappa'), with beta in logs.
        next_kappa = kappa + 1
        log_increment = (
            2 * _log_abs_difference(value, mean)
            - _LOG_TWO
            - np.logaddexp(0, -np.log(kappa))
        )
        return self._grow(
            (kappa / next_kappa) * mean + value / next_kappa,
            next_kappa,
            alpha + 0.5,
            np.logaddexp(log_beta, log_increment),
        )


@dataclass(frozen=True)
class PoissonGamma(_ConjugateModel):
    """Poisson counts per unit exposure with a gamma prior on the rate.

    Parameters
    ----------
    alpha : float
        Positive gamma shape.
    beta : float
        Positive gamma rate.

    Notes
    -----
    The predictive is negative binomial with size ``alpha`` and success
    probability ``beta / (beta + 1)``. A count ``x`` updates the gamma
    parameters to ``alpha + x`` and ``beta + 1``.

    References
    ----------
    Gelman et al. (2013), *Bayesian Data Analysis*, 3rd ed., section 2.5,
    Poisson likelihood with gamma prior and negative-binomial predictive.
    """

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        self._initialize(
            _positive(self.alpha, "alpha"), math.log(_positive(self.beta, "beta"))
        )

    def log_pred(self, x: float) -> _FloatArray:
        """Evaluate the negative-binomial predictive log mass for a count."""
        count = _count(x)
        alpha, log_beta = self._state
        log_zero_mass: _FloatArray = -alpha * np.logaddexp(0, -log_beta)
        # The binomial coefficient is exactly one at zero. Evaluating it
        # through betaln can overwhelm the tiny, negative log mass here.
        if count == 0.0:
            return log_zero_mass
        log_sum = np.logaddexp(np.log(alpha), math.log(count))
        log_coefficient = -betaln(alpha, count + 1) - log_sum
        return np.asarray(
            log_coefficient + log_zero_mass - count * np.logaddexp(0, log_beta)
        )

    def update(self, x: float) -> "PoissonGamma":
        """Advance each Gamma posterior and prepend the prior."""
        count = _count(x)
        alpha, log_beta = self._state
        # alpha' = alpha + x and beta' = beta + 1, with beta in logs.
        return self._grow(alpha + count, np.logaddexp(log_beta, 0))


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: float, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _count(x: float) -> float:
    value = _finite(x, "x")
    if value < 0.0 or not value.is_integer():
        raise ValueError("x must be a nonnegative integer count")
    return value


def _log_abs_difference(x: float, center: _FloatArray) -> _FloatArray:
    """Compute log absolute residuals, including residuals beyond float64 range."""
    with np.errstate(over="ignore", divide="ignore"):
        result = np.log(np.abs(x - center))
    overflow = np.isposinf(result)
    if np.any(overflow):
        result[overflow] = np.logaddexp(
            math.log(abs(x)), np.log(np.abs(center[overflow]))
        )
    return np.asarray(result)
