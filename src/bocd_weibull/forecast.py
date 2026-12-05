"""Posterior predictive distributions for the next change-point boundary."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp  # type: ignore[import-untyped]

from .detector import BOCPD, _nonnegative_integer
from .hazards import _log_event_probability


@dataclass(frozen=True, eq=False)
class ChangeTimeForecast:
    """PMF and CDF for steps 1 through the horizon, plus remaining tail mass."""

    pmf: NDArray[np.float64]
    cdf: NDArray[np.float64]
    tail_probability: float


def prob_change_within(detector: BOCPD, horizon: int) -> float:
    """Return the probability of a future boundary within ``horizon`` steps.

    Parameters
    ----------
    detector : BOCPD
        Detector whose current run-length posterior supplies the mixture weights.
    horizon : int
        Number of future samples. Zero returns zero probability.

    Returns
    -------
    float
        The posterior-weighted probability of an event in steps 1 to horizon.

    Notes
    -----
    At age ``r``, the conditional probability is one minus the product of
    step survival probabilities at ages ``r`` through ``r + horizon - 1``.
    See Agudelo-España et al. (2020), section 4.1, for residual-time inference.
    """
    steps = _nonnegative_integer(horizon, "horizon")
    if steps == 0:
        return 0.0
    ages = detector._ages
    log_survival = np.zeros(ages.shape, dtype=np.float64)
    # A cumulative hazard beyond float64 range gives zero survival mass.
    with np.errstate(over="ignore", divide="ignore"):
        for offset in range(steps):
            log_survival += detector.hazard.log_survival_step(ages + offset)
        log_events = _log_event_probability(np.log(-log_survival))
    return _probability(float(logsumexp(detector._log_posterior + log_events)))


def time_to_next_change(detector: BOCPD, horizon: int) -> ChangeTimeForecast:
    """Return the next-boundary PMF, CDF, and explicit probability beyond the horizon.

    Parameters
    ----------
    detector : BOCPD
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
    This conditions on the currently assigned hazard parameters. On each
    step, the PMF is the posterior mixture of survival to the previous step
    times the current hazard. See Agudelo-España et al. (2020), section 4.1.
    """
    steps = _nonnegative_integer(horizon, "horizon")
    log_pmf = np.empty(steps, dtype=np.float64)
    log_surviving_mass = detector._log_posterior.copy()
    with np.errstate(over="ignore"):
        for offset in range(steps):
            ages = detector._ages + offset
            log_pmf[offset] = logsumexp(
                log_surviving_mass + detector.hazard.log_hazard(ages)
            )
            log_surviving_mass += detector.hazard.log_survival_step(ages)
    tail = _probability(float(logsumexp(log_surviving_mass))) if steps else 1.0
    # Bound roundoff in cumulative probabilities from normalized mixtures.
    with np.errstate(under="ignore"):
        pmf = np.exp(np.minimum(log_pmf, 0.0))
        cdf = np.exp(np.minimum(np.logaddexp.accumulate(log_pmf), 0.0))
    return ChangeTimeForecast(pmf, cdf, tail)


def _probability(log_mass: float) -> float:
    """Convert a normalized log mass and absorb positive roundoff near zero."""
    return math.exp(min(log_mass, 0.0))
