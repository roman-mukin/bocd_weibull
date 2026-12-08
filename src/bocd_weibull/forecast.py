"""Posterior predictive distributions for the next change-point boundary."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp  # type: ignore[import-untyped]

from .detector import BOCD, _nonnegative_integer


@dataclass(frozen=True, eq=False)
class ChangeTimeForecast:
    """PMF and CDF for steps 1 through the horizon, plus remaining tail mass.

    Step ``k`` is a change between samples ``t + k - 1`` and ``t + k``, so
    entry ``k - 1`` refers to the ``k``-th upcoming sample starting a segment.
    """

    pmf: NDArray[np.float64]
    cdf: NDArray[np.float64]
    tail_probability: float


def prob_change_within(detector: BOCD, horizon: int) -> float:
    """Return the probability that one of the next ``horizon`` samples starts a segment.

    Parameters
    ----------
    detector : BOCD
        Detector whose current run-length posterior supplies the mixture weights.
    horizon : int
        Number of future samples. Zero returns zero probability.

    Returns
    -------
    float
        ``P(r_{t+k} = 0 for some k in 1..horizon | x_{1:t})``.

    Notes
    -----
    This is the last value of the cumulative distribution from
    ``time_to_next_change``. Step one is the change before the next sample,
    whose probability is ``detector.next_change_probability``. Before the
    first sample there is no earlier sample, so step one cannot be a change.
    See Agudelo-España et al. (2020), section 4.1, for residual-time inference.
    """
    forecast = time_to_next_change(detector, horizon)
    return float(forecast.cdf[-1]) if forecast.cdf.size else 0.0


def time_to_next_change(detector: BOCD, horizon: int) -> ChangeTimeForecast:
    """Return the next-change PMF, CDF, and explicit probability beyond the horizon.

    Parameters
    ----------
    detector : BOCD
        Detector whose current run-length posterior supplies the mixture weights.
    horizon : int
        Number of future samples included, starting at step one.

    Returns
    -------
    ChangeTimeForecast
        Entry ``i`` of either array refers to step ``i + 1``. A zero horizon
        returns empty arrays and a tail probability of one.

    Notes
    -----
    This conditions on the currently assigned hazard parameters. Step one
    has probability ``detector.next_change_probability``. The run that ends
    there has already produced the next change, so later steps mix only the
    continuing runs: survival to the previous step times the current hazard.
    Under the device clock, step ``k`` has probability
    ``(S(a + k - 1) - S(a + k)) / S(a)`` at the device age ``a`` of the last
    sample, whatever the run-length posterior.
    See Agudelo-España et al. (2020), section 4.1.
    """
    steps = _nonnegative_integer(horizon, "horizon")
    ages, log_surviving, started = detector._forecast_state()
    log_pmf = np.full(steps, -np.inf, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore"):
        if steps and started:
            log_pmf[0] = logsumexp(log_surviving[ages == 0])
            log_surviving[ages == 0] = -np.inf
        for offset in range(steps - 1):
            current = detector._hazard_ages(ages, offset)
            log_pmf[offset + 1] = logsumexp(
                log_surviving + detector.hazard.log_hazard(current)
            )
            log_surviving += detector.hazard.log_survival_step(current)
        tail = _probability(float(logsumexp(log_surviving))) if steps else 1.0
    # Bound roundoff in cumulative probabilities from normalized mixtures.
    with np.errstate(under="ignore"):
        pmf = np.exp(np.minimum(log_pmf, 0.0))
        cdf = np.exp(np.minimum(np.logaddexp.accumulate(log_pmf), 0.0))
    return ChangeTimeForecast(pmf, cdf, tail)


def _probability(log_mass: float) -> float:
    """Convert a normalized log mass and absorb positive roundoff near zero."""
    return math.exp(min(log_mass, 0.0))
