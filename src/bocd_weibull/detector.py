"""Online Bayesian inference for the current run length."""

import math
import operator
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp  # type: ignore[import-untyped]

from .hazards import Hazard
from .models import ObservationModel

InitialRunLength: TypeAlias = Literal["change", "stationary"] | ArrayLike
NanPolicy: TypeAlias = Literal["raise", "missing"]
HazardClock: TypeAlias = Literal["run_length", "device"]

_FloatArray = NDArray[np.float64]
_Ages = NDArray[np.intp]


@dataclass(frozen=True, eq=False)
class StepResult:
    """Snapshot of the detector after one time step.

    The run length ``r_t`` counts the earlier samples in the segment that
    contains the current sample, so ``r_t = 0`` means that the current sample
    starts a new segment. ``run_length_posterior[r]`` is
    ``P(r_t = r | x_{1:t})``. Ages removed by pruning have probability zero.
    With ``max_run_length``, the last entry holds all runs of at least that
    length.

    ``next_change_probability`` is ``P(r_{t+1} = 0 | x_{1:t})``, the chance
    that the next sample starts a new segment. It mixes the hazard over the
    posterior and equals the hazard under a constant hazard, so it is a
    forecast rather than an alert score. Use ``recent_change_probability``
    to alert on abrupt changes and ``change_since_start_probability`` on
    gradual ones. ``discarded_mass`` is the probability removed by
    ``prune_threshold`` in this step. ``n_steps`` counts processed time steps,
    including missing samples.
    """

    run_length_posterior: _FloatArray
    next_change_probability: float
    map_run_length: int
    expected_run_length: float
    log_evidence: float
    discarded_mass: float
    n_steps: int
    max_run_length: int | None

    def recent_change_probability(self, window: int) -> float:
        """Return the probability that a segment began in the last ``window`` samples.

        See ``BOCD.recent_change_probability``.
        """
        posterior = self.run_length_posterior
        return _recent_change(
            np.arange(posterior.size),
            posterior,
            window,
            self.n_steps,
            self.max_run_length,
        )

    def change_since_start_probability(self) -> float:
        """Return the probability that a segment began after the first sample.

        See ``BOCD.change_since_start_probability``.
        """
        posterior = self.run_length_posterior
        return _change_since_start(
            np.arange(posterior.size),
            posterior,
            self.n_steps,
            self.max_run_length,
        )


class BOCD:
    """Bayesian online change-point detector for a univariate series.

    Parameters
    ----------
    model : ObservationModel
        Observation model providing a fresh prior through ``reset()``.
    hazard : Hazard
        Next-step transition probabilities for each run length.
    max_run_length : int or None, optional
        Positive cap on tracked run lengths. A run that would grow past the
        cap is merged into the last bin, which then holds every run of at
        least ``max_run_length`` samples. The default keeps all ages.
    prune_threshold : float or None, optional
        Discard states whose predictive probability is below this value,
        while retaining age zero and the most probable state.
    initial_run_length : {'change', 'stationary'} or array_like, optional
        Distribution of the run length of the first sample. ``'change'``
        places a change just before the first sample. ``'stationary'`` treats
        the start of the stream as an arbitrary time in a renewal process and
        requires ``max_run_length``. An array gives ``P(r_1 = r)`` for
        ``r = 0, 1, ...``, for example a known component age.
    nan_policy : {'raise', 'missing'}, optional
        With ``'missing'``, a NaN sample advances time and may contain a
        change, but contributes no likelihood and no sufficient statistic.
    clock : {'run_length', 'device'}, optional
        Age at which the hazard is read. ``'run_length'`` uses the age of the
        current segment, so the hazard restarts after every change: a renewal
        process. ``'device'`` uses the age of the device, which keeps growing
        across changes, so a wear-out hazard makes changes more frequent
        towards the end of life.
    device_age : int, optional
        Device age at the first sample, in samples, for ``clock='device'``.

    Notes
    -----
    Internally the filter stores the predictive distribution
    ``P(r_{t+1} | x_{1:t})``. Each update conditions it on the new sample,
    which gives the reported posterior ``P(r_t | x_{1:t})``, and then applies
    the hazard transition. The recursion is exact without a cap or a
    probability cutoff, and the accumulated evidence is then exact too.

    With ``clock='device'``, the probability of a change between the samples
    at device ages ``a`` and ``a + 1`` is ``H(a)`` for every run length. The
    change points then form the discrete-time version of a nonhomogeneous
    Poisson process with cumulative intensity ``-log S(a)``. For
    ``WeibullHazard(scale, shape)`` that is ``(a / scale)**shape``, the power
    law (Weibull) process of repairable-system reliability: each change
    leaves the device as old as before rather than as good as new.
    ``(a / scale)**shape`` is the expected number of changes by age ``a``.
    The recursion is unchanged except for the hazard argument, so
    ``next_change_probability`` equals ``H`` at the current device age
    whatever the data, and a constant hazard gives the same detector under
    both clocks. The run length of the first sample is zero, because no
    earlier data reach the observation model and the hazard ignores it.

    Pruning drops states and renormalizes the rest. The cap instead merges
    every state at or beyond ``max_run_length`` into one bin labelled with
    the cap. The bin keeps the total probability and the sufficient
    statistics of its most probable member. Under the run-length clock its
    hazard age stays at the cap. The merge is exact while the merged states
    have seen the same data, as the initial states of a stationary start
    have. Otherwise it is an approximation introduced by this package; the
    cited papers do not use it.

    A stationary start uses the stationary distribution of the capped age
    chain, ``P(r_1 = r)`` proportional to ``S(r)`` below the cap and to
    ``S(cap) / H(cap)`` at the cap. Without the cap this is the normalized
    survival function that Adams and MacKay give as the initial run-length
    distribution when the last change before the data is unknown.

    Online updates keep only current hypotheses. ``detect`` collects history
    and can use quadratic memory on uncapped runs.

    References
    ----------
    Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
    equations (1)–(5) and Algorithm 1.
    Crow (1974), *Reliability Analysis for Complex, Repairable Systems*, in
    *Reliability and Biometry*, SIAM, 379–410, for the power law process.
    Rigdon and Basu (2000), *Statistical Methods for the Reliability of
    Repairable Systems*, Wiley, on renewal versus minimal-repair models.
    """

    def __init__(
        self,
        model: ObservationModel,
        hazard: Hazard,
        max_run_length: int | None = None,
        prune_threshold: float | None = None,
        *,
        initial_run_length: InitialRunLength = "change",
        nan_policy: NanPolicy = "raise",
        clock: HazardClock = "run_length",
        device_age: int = 0,
    ) -> None:
        self._max_run_length = (
            None
            if max_run_length is None
            else _positive_integer(max_run_length, "max_run_length")
        )
        if prune_threshold is not None and not 0.0 <= prune_threshold <= 1.0:
            raise ValueError("prune_threshold must be in [0, 1]")
        self._log_prune_threshold = (
            -math.inf if not prune_threshold else math.log(prune_threshold)
        )
        if nan_policy not in ("raise", "missing"):
            raise ValueError("nan_policy must be 'raise' or 'missing'")
        self._nan_policy = nan_policy
        self._device_age = _nonnegative_integer(device_age, "device_age")
        self._clock = _validate_clock(clock, initial_run_length, self._device_age)
        self._model = model
        self._hazard = hazard
        self._initial_ages, self._initial_log_weights = _initial_log_weights(
            hazard, initial_run_length, self._max_run_length
        )
        self.reset()

    @property
    def hazard(self) -> Hazard:
        """Hazard used by the detector."""
        return self._hazard

    @property
    def max_run_length(self) -> int | None:
        """Cap on tracked run lengths, or ``None``."""
        return self._max_run_length

    @property
    def clock(self) -> HazardClock:
        """Age at which the hazard is read: ``'run_length'`` or ``'device'``."""
        return self._clock

    @property
    def device_age(self) -> int:
        """Device age at the first sample, in samples."""
        return self._device_age

    @property
    def n_steps(self) -> int:
        """Number of processed time steps, including missing samples."""
        return self._n_steps

    @property
    def run_length_posterior(self) -> _FloatArray:
        """Return ``P(r_t = r | x_{1:t})`` for ``r = 0, 1, ...`` as a copy.

        Discarded ages have probability zero. The array is empty before the
        first time step.
        """
        if self._filtered_ages.size == 0:
            return np.zeros(0, dtype=np.float64)
        posterior = np.zeros(int(self._filtered_ages[-1]) + 1, dtype=np.float64)
        posterior[self._filtered_ages] = np.exp(self._log_filtered)
        return posterior

    @property
    def next_change_probability(self) -> float:
        """Probability that the next sample starts a new segment.

        Before the first step there is no earlier sample, so this is zero.
        Under a constant hazard it equals the hazard after every step.
        """
        if self._n_steps == 0:
            return 0.0
        return math.exp(float(self._log_posterior[0]))

    def recent_change_probability(self, window: int) -> float:
        """Return the probability that a segment began in the last ``window`` samples.

        This is ``P(r_t < window | x_{1:t})``, counting only changes between
        two processed samples. The start of the stream is not a change.
        A window of one scores only the latest sample. That needs a single
        decisive sample, so moderate shifts are seen only through a longer
        window that accumulates evidence over several samples.

        A change counts only while its start lies inside the window. If the
        detector needs more samples than the window to become confident, as
        with a slow drift, the start has left the window by then and the
        alert never fires. Use ``change_since_start_probability`` for such
        gradual changes.

        Parameters
        ----------
        window : int
            Positive number of recent samples. It may not exceed
            ``max_run_length``, whose last bin mixes older runs.

        Returns
        -------
        float
            Posterior probability of a change within the window.
        """
        return _recent_change(
            self._filtered_ages,
            np.exp(self._log_filtered),
            window,
            self._n_steps,
            self._max_run_length,
        )

    def change_since_start_probability(self) -> float:
        """Return the probability that a segment began after the first sample.

        At step ``t`` this is ``P(r_t < t - 1 | x_{1:t})``, the posterior
        probability of at least one change between two processed samples
        since the first sample or the last ``reset()``. It equals
        ``recent_change_probability(t - 1)``, a window that covers the whole
        stream, so a change keeps counting however many samples the detector
        needs to confirm it. Use it for gradual degradation, and call
        ``reset()`` when maintenance restores the monitored state.

        Each stable sample adds a little risk of a false alarm, so this
        probability needs a stricter threshold than a short window. Choose
        it on data without changes that last as long as the expected
        healthy period.

        Returns
        -------
        float
            Posterior probability of a change since the first sample. It is
            zero until the second sample.

        Raises
        ------
        ValueError
            If ``max_run_length`` is below ``t - 1``. The last bin then mixes
            the run that began with the first sample with runs that began
            later. Use ``recent_change_probability(max_run_length)`` instead.

        References
        ----------
        Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
        arXiv:0710.3742, section 2, for the run-length posterior.
        """
        return _change_since_start(
            self._filtered_ages,
            np.exp(self._log_filtered),
            self._n_steps,
            self._max_run_length,
        )

    @property
    def map_run_length(self) -> int:
        """Most probable run length, choosing the shortest age on a tie.

        On a long stable stretch, the posterior over long runs spreads across
        many ages, so the single most probable age can be short even when
        ``expected_run_length`` is long. Prefer the expected run length, the
        recent-change probability, or the full posterior for decisions.
        """
        self._require_step()
        return int(self._filtered_ages[np.argmax(self._log_filtered)])

    @property
    def expected_run_length(self) -> float:
        """Posterior mean of the run length, counting a capped bin at the cap."""
        self._require_step()
        return float(self._filtered_ages @ np.exp(self._log_filtered))

    @property
    def log_evidence(self) -> float:
        """Cumulative log predictive probability or density of observed data."""
        return self._log_evidence

    def reset(self) -> None:
        """Return the detector to the prior with no observations."""
        model = self._model.reset()
        if self._initial_ages.size > 1:
            model = model.select(np.zeros(self._initial_ages.size, dtype=np.intp))
        self._model = model
        self._ages = self._initial_ages.copy()
        self._log_posterior = self._initial_log_weights.copy()
        self._filtered_ages: _Ages = np.zeros(0, dtype=np.intp)
        self._log_filtered: _FloatArray = np.zeros(0, dtype=np.float64)
        self._log_evidence = 0.0
        self._n_steps = 0
        self._discarded_mass = 0.0

    def update(self, x: float) -> StepResult:
        """Process one sample and return an independent snapshot.

        With ``nan_policy='missing'``, NaN marks a missing sample.
        """
        self._advance(x)
        return StepResult(
            self.run_length_posterior,
            self.next_change_probability,
            self.map_run_length,
            self.expected_run_length,
            self.log_evidence,
            self._discarded_mass,
            self._n_steps,
            self._max_run_length,
        )

    def detect(self, series: Iterable[float]) -> list[StepResult]:
        """Reset, process each observation in order, and return the snapshots."""
        self.reset()
        return [self.update(x) for x in series]

    def _forecast_state(self) -> tuple[_Ages, _FloatArray, bool]:
        """Return predictive ages, their log weights, and whether a step occurred."""
        return self._ages, self._log_posterior.copy(), self._n_steps > 0

    def _hazard_ages(self, ages: _Ages, offset: int = 0) -> _Ages:
        """Return the age at which each state reads the hazard.

        ``ages`` are the run lengths of the next sample to process. The
        result is for the transition after the sample ``offset`` steps later;
        forecasts use ``offset > 0``. Under the run-length clock it is
        ``ages + offset``, capped at ``max_run_length``. Under the device
        clock it is the device age of that sample, the same for every state.
        """
        if self._clock == "device":
            age = self._device_age + self._n_steps + offset
            return np.full(ages.shape, age, dtype=np.intp)
        advanced = ages + offset
        cap = self._max_run_length
        return advanced if cap is None else np.minimum(advanced, cap)

    def _require_step(self) -> None:
        if self._n_steps == 0:
            raise ValueError("no time steps have been processed")

    def _is_missing(self, x: float) -> bool:
        if self._nan_policy == "raise":
            return False
        try:
            return math.isnan(float(x))
        except (TypeError, ValueError):
            return False  # The observation model reports invalid input.

    def _advance(self, x: float) -> None:
        """Condition on one sample, then apply the hazard to every run."""
        missing = self._is_missing(x)
        if missing:
            log_filtered, log_increment = self._log_posterior, 0.0
        else:
            log_filtered, log_increment = self._condition(x)
        ages, log_next, rows, dropped = self._transition(log_filtered)

        # The updated model holds the prior first and then every grown run,
        # in the order of the new states before merging and pruning.
        model = self._model.skip() if missing else self._model.update(x)
        if rows.size != self._ages.size + 1:
            model = model.select(rows)

        self._model = model
        self._filtered_ages = self._ages
        self._log_filtered = log_filtered
        self._ages = ages
        self._log_posterior = log_next
        self._log_evidence += log_increment
        self._discarded_mass = dropped
        self._n_steps += 1

    def _condition(self, x: float) -> tuple[_FloatArray, float]:
        """Weight each run by the predictive probability of ``x`` and normalize.

        Returns the log posterior ``P(r_t | x_{1:t})`` and the log predictive
        probability of ``x``, which is the step's increment of the evidence
        (Adams and MacKay, equation 3).
        """
        log_joint = self._log_posterior + self._model.log_pred(x)
        shift = float(np.max(log_joint))
        if not math.isfinite(shift):
            raise FloatingPointError("observation has no finite predictive probability")
        centered = log_joint - shift
        log_normalizer = float(logsumexp(centered))
        return centered - log_normalizer, shift + log_normalizer

    def _transition(
        self, log_filtered: _FloatArray
    ) -> tuple[_Ages, _FloatArray, _Ages, float]:
        """Let every run grow by one sample or end (Adams and MacKay, eqs. 4-5).

        Returns the new run lengths, their log probabilities
        ``P(r_{t+1} | x_{1:t})``, the row of the updated observation model
        that belongs to each of them, and the probability removed by pruning.
        """
        hazard_ages = self._hazard_ages(self._ages)
        log_grow = log_filtered + self._hazard.log_survival_step(hazard_ages)
        with np.errstate(divide="ignore"):
            log_change = float(
                logsumexp(log_filtered + self._hazard.log_hazard(hazard_ages))
            )
        # All ending runs merge into the new run of length zero.
        ages: _Ages = np.concatenate(([0], self._ages + 1), dtype=np.intp)
        log_next = np.concatenate(([log_change], log_grow))
        rows = np.arange(ages.size, dtype=np.intp)
        cap = self._max_run_length
        if cap is not None and ages[-1] > cap:
            ages, log_next, rows = _merge_overflow(ages, log_next, rows, cap)

        possible = np.isfinite(log_next)
        if not np.any(possible):
            raise FloatingPointError("no run-length state has positive probability")
        keep = possible & (log_next >= self._log_prune_threshold)
        keep[np.argmax(np.where(possible, log_next, -np.inf))] = True
        keep[0] = True  # Keep the new-segment state even at zero probability.
        dropped = 0.0
        if not np.all(keep):
            with np.errstate(divide="ignore", under="ignore"):
                dropped = float(np.exp(logsumexp(log_next[~keep])))
        kept = log_next[keep]
        return ages[keep], kept - float(logsumexp(kept)), rows[keep], dropped


def _merge_overflow(
    ages: _Ages, log_probabilities: _FloatArray, rows: _Ages, cap: int
) -> tuple[_Ages, _FloatArray, _Ages]:
    """Merge the sorted states at and beyond ``cap`` into one bin at the cap.

    The bin gets the summed probability and the model row of its most
    probable member.
    """
    first = int(np.searchsorted(ages, cap))
    tail = log_probabilities[first:]
    row = rows[first + int(np.argmax(tail))]
    with np.errstate(divide="ignore"):
        merged = float(logsumexp(tail))
    return (
        np.append(ages[:first], cap).astype(np.intp),
        np.append(log_probabilities[:first], merged),
        np.append(rows[:first], row).astype(np.intp),
    )


def _validate_clock(
    clock: HazardClock, initial: InitialRunLength, device_age: int
) -> HazardClock:
    """Check that the start options suit the hazard clock.

    ``device_age`` must already be a checked nonnegative integer.
    """
    if clock not in ("run_length", "device"):
        raise ValueError("clock must be 'run_length' or 'device'")
    if clock == "run_length" and device_age != 0:
        raise ValueError("device_age applies only to clock='device'")
    if clock == "device" and not (isinstance(initial, str) and initial == "change"):
        raise ValueError("initial_run_length applies only to clock='run_length'")
    return clock


def _initial_log_weights(
    hazard: Hazard, initial: InitialRunLength, cap: int | None
) -> tuple[_Ages, _FloatArray]:
    """Return the ages and normalized log weights of ``P(r_1 = r)``."""
    if isinstance(initial, str):
        if initial == "change":
            return np.zeros(1, dtype=np.intp), np.zeros(1, dtype=np.float64)
        if initial != "stationary":
            raise ValueError(
                "initial_run_length must be 'change', 'stationary', or probabilities"
            )
        if cap is None:
            raise ValueError("a stationary start needs max_run_length")
        ages = np.arange(cap + 1, dtype=np.intp)
        # Stationary law of the capped age chain: S(r) below the cap and
        # S(cap) / H(cap) for the bin that the chain never leaves by growth.
        with np.errstate(over="ignore"):
            log_weights = np.concatenate(
                ([0.0], np.cumsum(hazard.log_survival_step(ages[:-1])))
            )
            log_weights[-1] -= float(hazard.log_hazard(ages[-1:])[0])
    else:
        probabilities = np.asarray(initial, dtype=np.float64)
        if (
            probabilities.ndim != 1
            or probabilities.size == 0
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
        ):
            raise ValueError(
                "initial_run_length probabilities must be a nonempty 1-D array "
                "of finite nonnegative values"
            )
        if not math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-9):
            raise ValueError("initial_run_length probabilities must sum to one")
        if cap is not None and probabilities.size > cap + 1:
            raise ValueError("initial_run_length extends beyond max_run_length")
        ages = np.arange(probabilities.size, dtype=np.intp)
        with np.errstate(divide="ignore"):
            log_weights = np.log(probabilities)
    if np.any(np.isnan(log_weights) | np.isposinf(log_weights)):
        raise FloatingPointError("initial run-length weights are not finite")
    keep = np.isfinite(log_weights)
    ages, log_weights = ages[keep], log_weights[keep]
    return ages, log_weights - float(logsumexp(log_weights))


def _recent_change(
    ages: NDArray[np.integer],
    probabilities: _FloatArray,
    window: int,
    n_steps: int,
    cap: int | None,
) -> float:
    """Sum the posterior over segments that began between processed samples."""
    span = _positive_integer(window, "window")
    if cap is not None and span > cap:
        raise ValueError("window must not exceed max_run_length")
    # A run of r samples before sample t began at t - r; t - r >= 2 for a change.
    recent = ages < min(span, n_steps - 1)
    return min(float(probabilities[recent].sum()), 1.0)


def _change_since_start(
    ages: NDArray[np.integer],
    probabilities: _FloatArray,
    n_steps: int,
    cap: int | None,
) -> float:
    """Sum the posterior over segments that began after the first sample."""
    if n_steps <= 1:
        return 0.0
    if cap is not None and n_steps - 1 > cap:
        raise ValueError(
            "change_since_start_probability needs max_run_length >= n_steps - 1; "
            "use recent_change_probability(max_run_length) instead"
        )
    return _recent_change(ages, probabilities, n_steps - 1, n_steps, cap)


def _nonnegative_integer(value: int, name: str) -> int:
    return _integer_at_least(value, 0, f"{name} must be a nonnegative integer")


def _positive_integer(value: int, name: str) -> int:
    return _integer_at_least(value, 1, f"{name} must be a positive integer")


def _integer_at_least(value: int, minimum: int, message: str) -> int:
    """Return ``value`` as an int, rejecting booleans, floats and small values."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(message)
    try:
        result = operator.index(value)
    except TypeError as error:
        raise TypeError(message) from error
    if result < minimum:
        raise ValueError(message)
    return result
