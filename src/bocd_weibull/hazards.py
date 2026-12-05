"""Discrete change-point hazards on nonnegative integer run lengths."""

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

_LOG_TWO = math.log(2.0)
_LOG_FLOAT_EPS = math.log(np.finfo(np.float64).eps)


class Hazard(Protocol):
    """Vectorized transition probabilities for a segment of age ``r``.

    For a positive integer segment duration ``D``, the hazard is
    ``H(r) = P(D = r + 1 | D > r)``. Both methods return float64 arrays
    with the same shape as the input array of nonnegative integers.

    References
    ----------
    Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
    equations (4), (5), and (7). The protocol uses an age argument ``r``
    where equations (4) and (5) call the gap hazard at ``r + 1``.
    """

    def log_hazard(self, r: NDArray[np.integer[Any]]) -> NDArray[np.float64]:
        """Return ``log(H(r))`` for a change on the next step."""
        ...

    def log_survival_step(self, r: NDArray[np.integer[Any]]) -> NDArray[np.float64]:
        """Return ``log(1 - H(r))`` for continuing the segment one more step."""
        ...


@dataclass(frozen=True)
class ConstantHazard:
    """Memoryless hazard with geometric segment durations.

    Parameters
    ----------
    lam : float
        Mean segment duration in steps. Must be finite and at least one.
        ``lam=1`` means the segment ends on the next step with probability one.

    References
    ----------
    Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
    section 2.1 following equation (5), with ``H(r) = 1 / lam``.

    Examples
    --------
    >>> np.exp(ConstantHazard(4).log_hazard([0, 3]))
    array([0.25, 0.25])
    """

    lam: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.lam) or self.lam < 1:
            raise ValueError("lam must be finite and at least one")

    def log_hazard(self, r: ArrayLike) -> NDArray[np.float64]:
        """Return ``log(H(r))`` at each nonnegative integer age."""
        ages = _validate_ages(r)
        return np.full(ages.shape, -math.log(self.lam), dtype=np.float64)

    def log_survival_step(self, r: ArrayLike) -> NDArray[np.float64]:
        """Return ``log(1 - H(r))`` at each nonnegative integer age."""
        ages = _validate_ages(r)
        lam = float(self.lam)
        if lam == 1.0:
            log_survival = -math.inf
        elif lam <= 2.0:
            log_survival = math.log((lam - 1.0) / lam)
        else:
            log_survival = math.log1p(-1.0 / lam)
        return np.full(ages.shape, log_survival, dtype=np.float64)


@dataclass(frozen=True)
class WeibullHazard:
    """Age-dependent hazard from the type I discrete Weibull law.

    Parameters
    ----------
    scale : float
        Weibull scale in steps. Must be finite and positive.
    shape : float
        Weibull shape. Must be finite and positive. The hazard decreases
        below one, is constant at one, and increases above one.

    Notes
    -----
    With ``S(r) = P(D > r) = exp(-(r / scale)**shape)``, the hazard is
    ``H(r) = 1 - S(r + 1) / S(r)``. The implementation evaluates the
    cumulative-hazard increment without subtracting nearby powers. It uses
    the log-probability formulas directly and applies no probability clipping.

    References
    ----------
    Nakagawa and Osaki (1975), *The Discrete Weibull Distribution*,
    IEEE Transactions on Reliability, 24(5), 300–301.
    Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
    equations (4), (5), and (7).

    Examples
    --------
    >>> np.exp(WeibullHazard(scale=2, shape=1).log_hazard([0, 3])).round(6)
    array([0.393469, 0.393469])
    """

    scale: float
    shape: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")
        if not math.isfinite(self.shape) or self.shape <= 0:
            raise ValueError("shape must be finite and positive")

    def log_hazard(self, r: ArrayLike) -> NDArray[np.float64]:
        """Return ``log(H(r))`` at each nonnegative integer age."""
        return _log_event_probability(self._log_increment(r))

    def log_survival_step(self, r: ArrayLike) -> NDArray[np.float64]:
        """Return ``log(1 - H(r))`` at each nonnegative integer age."""
        with np.errstate(over="ignore", under="ignore"):
            return np.asarray(-np.exp(self._log_increment(r)))

    def _log_increment(self, r: ArrayLike) -> NDArray[np.float64]:
        """Return the log of ``((r + 1) / scale)**shape - (r / scale)**shape``.

        For positive ages, factor out the upper power. The remaining factor
        is ``1 - exp(-shape * log1p(1 / r))``. At age zero the lower power
        vanishes. At shape one the increment is ``1 / scale`` at every age.
        """
        ages = _validate_ages(r)
        scale = float(self.scale)
        shape = float(self.shape)
        log_scale = math.log(scale)
        log_increment = np.full(ages.shape, -shape * log_scale, dtype=np.float64)
        if shape == 1.0:
            return log_increment

        positive = ages > 0
        active_ages = ages[positive].astype(np.uint64, copy=False)
        log_ratio = _log_scaled_upper_age(active_ages, scale, log_scale)
        log_exponent = math.log(shape) + np.log(np.log1p(1.0 / active_ages))
        with np.errstate(over="ignore", under="ignore"):
            log_increment[positive] = shape * log_ratio + _log_event_probability(
                log_exponent
            )
        return log_increment


def _validate_ages(r: ArrayLike) -> NDArray[np.integer[Any]]:
    ages = np.asarray(r)
    if ages.dtype.kind not in "iu" or np.any(ages < 0):
        raise ValueError("r must contain nonnegative integer run lengths")
    return ages


def _log_scaled_upper_age(
    r: NDArray[np.uint64], scale: float, log_scale: float
) -> NDArray[np.float64]:
    """Evaluate ``log((r + 1) / scale)`` without losing a small age-scale difference."""
    # Keeping the integer halves separate preserves the unit increment even
    # when r + 1 is too large to represent as an integer in float64.
    block = np.uint64(1 << 32)
    high = (r // block).astype(np.float64) * float(block)
    low = (r % block).astype(np.float64) + 1.0
    upper = high + low

    # Use the relative difference when the ratio is near one. Elsewhere,
    # subtract the logs to avoid underflow or overflow in the ratio.
    near_scale = (upper >= 0.5 * scale) & (0.5 * upper <= scale)
    log_ratio: NDArray[np.float64] = np.log(upper) - log_scale
    log_ratio[near_scale] = np.log1p(
        ((high[near_scale] - scale) + low[near_scale]) / scale
    )
    return log_ratio


def _log_event_probability(log_increment: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``log(1 - exp(-increment))`` from a log cumulative-hazard increment.

    Use Mächler (2012), *Accurately Computing log(1 − exp(−|a|))*,
    equation (7), with the split at ``increment = log(2)``. Below float64
    epsilon, ``(1 - exp(-increment)) / increment`` differs from one by at
    most half an epsilon. Returning the log increment in this range also
    preserves finite log probabilities when the increment would underflow.
    """
    result: NDArray[np.float64] = log_increment.copy()
    evaluate = log_increment > _LOG_FLOAT_EPS
    with np.errstate(over="ignore", under="ignore"):
        increment = np.exp(log_increment[evaluate])
        small = increment <= _LOG_TWO
        log_probability = np.empty_like(increment)
        log_probability[small] = np.log(-np.expm1(-increment[small]))
        log_probability[~small] = np.log1p(-np.exp(-increment[~small]))
    result[evaluate] = log_probability
    return result
