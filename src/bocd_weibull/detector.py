"""Online Bayesian inference for the current run length."""

import math
import operator
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp  # type: ignore[import-untyped]

from .hazards import Hazard
from .models import ObservationModel


@dataclass(frozen=True, eq=False)
class StepResult:
    """Snapshot of one update with the posterior indexed by run length.

    ``change_probability`` is the chance of a boundary after the current
    observation. ``previous_change_probability`` is the chance of a boundary
    immediately before it, given the current observation. It is ``None`` for
    the first observation, when the initial boundary is fixed by construction.
    ``discarded_mass`` is the posterior mass removed by truncation this step.
    """

    run_length_posterior: NDArray[np.float64]
    change_probability: float
    previous_change_probability: float | None
    map_run_length: int
    expected_run_length: float
    log_evidence: float
    discarded_mass: float


class BOCPD:
    """Bayesian online change-point detector for a univariate series.

    Parameters
    ----------
    model : ObservationModel
        Observation model providing a fresh prior through ``reset()``.
    hazard : Hazard
        Next-step transition probabilities for each run length.
    max_run_length : int or None, optional
        Inclusive cap on retained run lengths. The default keeps all ages.
    prune_threshold : float or None, optional
        Discard states below this posterior probability, while retaining
        age zero and the most probable state within the age cap.

    Notes
    -----
    The filter uses normalized log posteriors and accumulates predictive log
    normalizers. The recursion is exact without a cap or probability cutoff.
    When either is used, retained probabilities are renormalized. Evidence
    then accumulates predictive probabilities from the approximate filter.
    Online updates keep only current hypotheses. ``detect`` collects history
    and can use quadratic memory on uncapped runs.

    References
    ----------
    Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
    equations (1)–(5) and Algorithm 1. The initial run length is zero.
    """

    def __init__(
        self,
        model: ObservationModel,
        hazard: Hazard,
        max_run_length: int | None = None,
        prune_threshold: float | None = None,
    ) -> None:
        self._max_run_length = (
            None
            if max_run_length is None
            else _nonnegative_integer(max_run_length, "max_run_length")
        )
        if prune_threshold is not None and not 0.0 <= prune_threshold <= 1.0:
            raise ValueError("prune_threshold must be in [0, 1]")
        self._log_prune_threshold = (
            -math.inf if not prune_threshold else math.log(prune_threshold)
        )
        self._model = model
        self._hazard = hazard
        self.reset()

    @property
    def hazard(self) -> Hazard:
        """Hazard used by the detector."""
        return self._hazard

    @property
    def run_length_posterior(self) -> NDArray[np.float64]:
        """Return a copy of the current posterior, with zero for discarded ages."""
        posterior = np.zeros(int(self._ages[-1]) + 1, dtype=np.float64)
        posterior[self._ages] = np.exp(self._log_posterior)
        return posterior

    @property
    def change_probability(self) -> float:
        """Posterior probability that the segment ended after the latest sample."""
        return math.exp(float(self._log_posterior[0]))

    @property
    def previous_change_probability(self) -> float | None:
        """Posterior probability of a boundary just before the latest sample."""
        return self._previous_change_probability

    @property
    def map_run_length(self) -> int:
        """Most probable run length, choosing the shortest age on a tie."""
        return int(self._ages[np.argmax(self._log_posterior)])

    @property
    def expected_run_length(self) -> float:
        """Posterior mean of the run length."""
        return float(self._ages @ np.exp(self._log_posterior))

    @property
    def log_evidence(self) -> float:
        """Cumulative log predictive probability or density of observed data."""
        return self._log_evidence

    def reset(self) -> None:
        """Return the detector to the prior with no observations."""
        self._model = self._model.reset()
        self._ages = np.array([0], dtype=np.intp)
        self._log_posterior = np.array([0.0], dtype=np.float64)
        self._log_evidence = 0.0
        self._has_observations = False
        self._previous_change_probability: float | None = None
        self._discarded_mass = 0.0

    def update(self, x: float) -> StepResult:
        """Process one observation and return an independent snapshot."""
        self._advance(x)
        return StepResult(
            self.run_length_posterior,
            self.change_probability,
            self.previous_change_probability,
            self.map_run_length,
            self.expected_run_length,
            self.log_evidence,
            self._discarded_mass,
        )

    def detect(self, series: Iterable[float]) -> list[StepResult]:
        """Reset, process each observation in order, and return the snapshots."""
        self.reset()
        return [self.update(x) for x in series]

    def _advance(self, x: float) -> None:
        # Eq. (3) uses the same predictive probability on both branches.
        log_joint = self._log_posterior + self._model.log_pred(x)
        shift = float(np.max(log_joint))
        if not math.isfinite(shift):
            raise FloatingPointError("observation has no finite predictive probability")
        centered = log_joint - shift
        log_normalizer = float(logsumexp(centered))
        conditioned = centered - log_normalizer
        previous = math.exp(float(conditioned[0])) if self._has_observations else None

        growth = conditioned + self._hazard.log_survival_step(self._ages)
        change = float(logsumexp(conditioned + self._hazard.log_hazard(self._ages)))
        ages = np.concatenate(([0], self._ages + 1), dtype=np.intp)
        candidate = np.concatenate(([change], growth))
        eligible = np.isfinite(candidate)
        if self._max_run_length is not None:
            eligible &= ages <= self._max_run_length
        if not np.any(eligible):
            raise FloatingPointError(
                "no positive-probability state within max_run_length"
            )

        retain = eligible & (candidate >= self._log_prune_threshold)
        retain[np.argmax(np.where(eligible, candidate, -np.inf))] = True
        retain[0] = True  # Keep a slot for the reset state even at zero mass.
        dropped = (
            float(np.exp(logsumexp(candidate[~retain]))) if not np.all(retain) else 0.0
        )
        retained = candidate[retain]
        posterior = retained - float(logsumexp(retained))
        next_model = self._model.update(x)
        if not np.all(retain):
            next_model = next_model.select(np.flatnonzero(retain))

        self._model = next_model
        self._ages = ages[retain]
        self._log_posterior = posterior
        self._log_evidence += shift + log_normalizer
        self._previous_change_probability = previous
        self._discarded_mass = dropped
        self._has_observations = True


bocd = BOCPD


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a nonnegative integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a nonnegative integer") from error
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result
