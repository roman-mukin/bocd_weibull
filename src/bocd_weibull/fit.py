"""Estimate hazard parameters and observed-information uncertainty."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize  # type: ignore[import-untyped]
from scipy.special import logsumexp, ndtri  # type: ignore[import-untyped]

from .detector import (
    HazardClock,
    InitialRunLength,
    NanPolicy,
    _initial_log_weights,
    _nonnegative_integer,
    _positive_integer,
    _validate_clock,
)
from .hazards import ConstantHazard, Hazard, WeibullHazard
from .models import ObservationModel

_FloatArray = NDArray[np.float64]
_Objective = Callable[[_FloatArray], float]
_Bounds = list[tuple[float, float]]
_Intervals = dict[str, tuple[float, float]]
_FirstSegment = tuple[_FloatArray, float]


@dataclass(frozen=True, eq=False)
class HazardFitResult:
    """Empirical-Bayes estimate with its observed-information uncertainty.

    ``standard_errors`` are on the parameter scale. ``log_covariance`` is the
    inverse observed information of the log parameters, ordered like
    ``estimates``. Both are ``None`` when the estimate is on a search bound,
    optimization failed, or the observed information is unusable.
    """

    hazard: ConstantHazard | WeibullHazard
    estimates: dict[str, float]
    standard_errors: dict[str, float] | None
    log_covariance: _FloatArray | None
    log_evidence: float
    converged: bool
    message: str
    n_iterations: int

    def confidence_intervals(self, level: float = 0.95) -> _Intervals | None:
        """Return Wald intervals built on the log scale and mapped back.

        The intervals are positive and asymmetric on the parameter scale.
        They are ``None`` when ``log_covariance`` is.
        """
        return _log_wald_intervals(self.estimates, self.log_covariance, level)


@dataclass(frozen=True, eq=False)
class WeibullDurationFitResult:
    """Discrete duration MLE with its observed-information uncertainty.

    Standard errors are on the parameter scale and ``log_covariance`` is on
    the log-parameter scale, as in ``HazardFitResult``.
    """

    hazard: WeibullHazard
    estimates: dict[str, float]
    standard_errors: dict[str, float] | None
    log_covariance: _FloatArray | None
    log_likelihood: float
    converged: bool
    message: str
    n_iterations: int

    def confidence_intervals(self, level: float = 0.95) -> _Intervals | None:
        """Return Wald intervals built on the log scale and mapped back."""
        return _log_wald_intervals(self.estimates, self.log_covariance, level)


def fit_hazard(
    series: Iterable[float],
    model: ObservationModel,
    hazard: Literal["weibull", "constant"] = "weibull",
    *,
    initial_run_length: InitialRunLength = "change",
    max_run_length: int | None = None,
    nan_policy: NanPolicy = "raise",
    clock: HazardClock = "run_length",
    device_age: int = 0,
) -> HazardFitResult:
    """Maximize the exact log evidence with fixed observation-model priors.

    Parameters
    ----------
    series : iterable of float
        Nonempty training observations in chronological order.
    model : ObservationModel
        Observation model. Its hyperparameters remain fixed during fitting.
    hazard : {'weibull', 'constant'}, optional
        Duration family. The constant case uses the shape-one Weibull limit
        and reports the equivalent geometric mean duration ``lam``.
    initial_run_length : {'change', 'stationary'} or array_like, optional
        Run length of the first sample, as in ``BOCD``. A stationary start
        suits a training window cut from a longer stream, whose first
        segment began before the window. It is rebuilt for each candidate.
    max_run_length : int or None, optional
        Cap that defines a stationary start, as in ``BOCD``. The first
        segment then ages as in a capped detector. Required for, and only
        used by, ``initial_run_length='stationary'``.
    nan_policy : {'raise', 'missing'}, optional
        With ``'missing'``, NaN marks a missing sample, as in ``BOCD``.
    clock : {'run_length', 'device'}, optional
        Age at which the hazard is read, as in ``BOCD``. With ``'device'``
        the fit estimates the cumulative intensity ``(a / scale)**shape`` of
        a power law process in device age ``a``.
    device_age : int, optional
        Device age at the first sample, in samples, for ``clock='device'``.

    Returns
    -------
    HazardFitResult
        Fitted hazard, estimates, uncertainty, and optimization diagnostics.

    Notes
    -----
    The fit is only as good as the observation model. If a known noise
    variance is too small, extra change points explain the excess noise, so
    the scale and shape shrink while the standard errors do not show the
    bias. ``NormalGamma`` learns the variance of each segment and is the
    safer choice for fitting.

    The exact segment likelihood table uses quadratic memory. The numerical
    search uses log scale and log shape, on scale bounds ``[0.001, max(1e5,
    1000 * len(series))]`` and shape bounds ``[0.02, 100]``. Boundary
    solutions are reported as such and have no Hessian standard errors.

    Under the device clock the segmentation prior multiplies ``H`` or
    ``1 - H`` at the device age of each pair of consecutive samples. It is a
    product partition prior whose cohesion depends on where a segment lies,
    and the same backward sum gives the exact likelihood. The first segment
    needs no start law, because the hazard ignores the run length. A single
    record identifies the intensity only through the changes it contains.

    References
    ----------
    Turner, Saatçi and Rasmussen (2009), *Adaptive Sequential Bayesian Change
    Point Detection*. The exact likelihood is evaluated using Fearnhead
    (2006), equations (1)–(3). Barry and Hartigan (1992), *Product Partition
    Models for Change Point Problems*, Annals of Statistics 20(1), 260–279,
    for priors whose cohesion depends on segment position.
    """
    if hazard not in ("weibull", "constant"):
        raise ValueError("hazard must be 'weibull' or 'constant'")
    age = _nonnegative_integer(device_age, "device_age")
    _validate_clock(clock, initial_run_length, age)
    if nan_policy not in ("raise", "missing"):
        raise ValueError("nan_policy must be 'raise' or 'missing'")
    data = _training_series(series, allow_missing=nan_policy == "missing")
    start_kind = initial_run_length if isinstance(initial_run_length, str) else "array"
    if max_run_length is not None and start_kind != "stationary":
        raise ValueError("max_run_length applies only to a stationary start")
    cap = (
        None
        if max_run_length is None
        else _positive_integer(max_run_length, "max_run_length")
    )
    # Check the start option now; a stationary start depends on each candidate.
    _initial_log_weights(WeibullHazard(1.0, 1.0), initial_run_length, cap)
    segments = _segment_log_likelihoods(data, model)

    def objective(log_parameters: _FloatArray) -> float:
        candidate = _weibull(log_parameters)
        if clock == "device":
            return -_log_evidence_device(segments, candidate, age)
        first = None
        if start_kind != "change":
            ages, log_weights = _initial_log_weights(candidate, initial_run_length, cap)
            first = _first_segment(candidate, ages, log_weights, len(data), cap)
        return -_log_evidence(segments, candidate, first)

    starts = _starting_points(len(data), clock, age)
    bounds = _search_bounds(len(data) + age)
    if hazard == "constant":
        # A constant hazard is the Weibull law with shape one: search the scale.
        starts = [start[:1] for start in starts]
        bounds = bounds[:1]
    result, parameters, converged, message = _optimize(objective, starts, bounds)
    log_covariance = (
        _log_parameter_covariance(objective, parameters) if converged else None
    )
    fitted: ConstantHazard | WeibullHazard
    if hazard == "constant":
        fitted, estimates, errors, log_covariance = _as_constant(
            _weibull(parameters), log_covariance
        )
    else:
        fitted = _weibull(parameters)
        estimates, errors = _weibull_estimates(fitted, log_covariance)
    if errors is None and converged:
        message += "; observed information does not identify standard errors"
    return HazardFitResult(
        fitted,
        estimates,
        errors,
        log_covariance,
        -float(result.fun),
        converged,
        message,
        int(result.nit),
    )


def fit_weibull_durations(
    durations: Iterable[int], event_observed: Iterable[bool] | None = None
) -> WeibullDurationFitResult:
    """Fit the discrete Weibull law to complete and right-censored durations.

    Parameters
    ----------
    durations : iterable of int
        Segment lengths in steps. Events require a positive length.
        A censored length ``c`` means survival through step ``c``.
    event_observed : iterable of bool or None, optional
        True for complete durations and False for right-censored durations.
        By default all entries are complete. At least one event is required.

    Returns
    -------
    WeibullDurationFitResult
        Maximum-likelihood estimate and observed-information uncertainty.

    References
    ----------
    Nakagawa and Osaki (1975), *The Discrete Weibull Distribution*. The
    likelihood uses event mass ``S(d-1) - S(d)`` and censored survival ``S(c)``.
    This uses the same log-parameter search bounds as ``fit_hazard``, with
    the longest supplied duration in place of the training series length.
    """
    observed_lengths = [_nonnegative_integer(d, "duration") for d in durations]
    events = (
        [True] * len(observed_lengths)
        if event_observed is None
        else list(event_observed)
    )
    if len(events) != len(observed_lengths) or any(
        not isinstance(e, (bool, np.bool_)) for e in events
    ):
        raise ValueError("event_observed must supply one boolean per duration")
    if not any(events):
        raise ValueError("at least one observed event is required")
    lengths = np.array(observed_lengths, dtype=np.int64)
    complete = lengths[np.array(events, dtype=bool)]
    censored = lengths[~np.array(events, dtype=bool)]
    if np.any(complete == 0):
        raise ValueError("observed durations must be positive")

    def objective(parameters: _FloatArray) -> float:
        return -_duration_log_likelihood(complete, censored, _weibull(parameters))

    scale = math.exp(float(np.mean(np.log(complete))))
    result, parameters, converged, message = _optimize(
        objective,
        [(scale, 1.0), (scale, 0.55), (scale, 2.5)],
        _search_bounds(int(np.max(lengths))),
    )
    fitted = _weibull(parameters)
    log_covariance = (
        _log_parameter_covariance(objective, parameters) if converged else None
    )
    estimates, errors = _weibull_estimates(fitted, log_covariance)
    if errors is None and converged:
        message += "; observed information does not identify standard errors"
    return WeibullDurationFitResult(
        fitted,
        estimates,
        errors,
        log_covariance,
        -float(result.fun),
        converged,
        message,
        int(result.nit),
    )


def _training_series(series: Iterable[float], allow_missing: bool) -> tuple[float, ...]:
    """Return the series as floats; NaN is allowed only as a missing sample."""
    data = tuple(float(x) for x in series)
    if not data or all(math.isnan(x) for x in data):
        raise ValueError("series must contain finite observations")
    for x in data:
        if math.isinf(x) or (math.isnan(x) and not allow_missing):
            raise ValueError("series must contain finite observations")
    return data


def _starting_points(
    size: int, clock: HazardClock, device_age: int
) -> list[tuple[float, ...]]:
    """Return three ``(scale, shape)`` starts: flat, falling and rising hazard."""
    scale = max(1.0, math.sqrt(size))
    if clock == "device":
        # Give every start the same change rate, 1 / scale, at mid-record.
        middle = device_age + size / 2
        return [
            ((shape * middle ** (shape - 1) * scale) ** (1 / shape), shape)
            for shape in (1.0, 0.55, 2.5)
        ]
    return [(scale, 1.0), (scale / 2, 0.55), (scale * 2, 2.5)]


def _as_constant(
    weibull: WeibullHazard, log_covariance: _FloatArray | None
) -> tuple[
    ConstantHazard, dict[str, float], dict[str, float] | None, _FloatArray | None
]:
    """Express a shape-one Weibull fit by the mean geometric duration ``lam``.

    With ``a = 1 / scale`` the hazard is ``1 - exp(-a)``, so
    ``lam = 1 / (1 - exp(-a))``. The delta method multiplies the log-scale
    variance by the square of ``d log(lam) / d log(scale) = a / expm1(a)``,
    written below in a form that cannot overflow.
    """
    a = 1.0 / weibull.scale
    lam = -1.0 / math.expm1(-a)
    errors = None
    if log_covariance is not None:
        slope = a * math.exp(-a) / -math.expm1(-a)
        log_covariance = log_covariance * slope**2
        errors = {"lam": lam * math.sqrt(float(log_covariance[0, 0]))}
    return ConstantHazard(lam), {"lam": lam}, errors, log_covariance


def _segment_log_likelihoods(
    data: tuple[float, ...], model: ObservationModel
) -> _FloatArray:
    """Integrate each possible segment by multiplying its conjugate predictives.

    A missing sample (NaN) adds no likelihood and ages every run.
    """
    segments = np.empty((len(data), len(data)), dtype=np.float64)
    prefix = np.array([0.0])
    state = model.reset()
    for end, x in enumerate(data):
        missing = math.isnan(x)
        ending_here = prefix if missing else prefix + state.log_pred(x)
        segments[end::-1, end] = ending_here
        if end + 1 < len(data):
            state = state.skip() if missing else state.update(x)
            prefix = np.concatenate(([0.0], ending_here))
    return segments


def _first_segment(
    hazard: Hazard,
    ages: NDArray[np.intp],
    log_weights: _FloatArray,
    size: int,
    cap: int | None,
) -> _FirstSegment:
    """Return log P(first segment has length 1..size-1) and log P(length >= size).

    The first sample has run length ``ages`` with probabilities
    ``exp(log_weights)``. With a cap, hazard ages stop at the cap, as in a
    capped detector.
    """
    grid = np.arange(int(ages[-1]) + size, dtype=np.intp)
    if cap is not None:
        grid = np.minimum(grid, cap)
    log_hazard = hazard.log_hazard(grid)
    log_step = hazard.log_survival_step(grid)
    masses = np.empty(size - 1, dtype=np.float64)
    surviving = log_weights.copy()
    with np.errstate(divide="ignore", over="ignore"):
        for length in range(size - 1):
            masses[length] = logsumexp(surviving + log_hazard[ages + length])
            surviving = surviving + log_step[ages + length]
        tail = float(logsumexp(surviving))
    return masses, tail


def _log_evidence(
    segments: _FloatArray, hazard: Hazard, first: _FirstSegment | None = None
) -> float:
    """Sum all segmentations in log space by Fearnhead (2006), Eqs. (2)–(3).

    ``first`` replaces the duration law of the first segment, for a start
    other than a change just before the first sample.
    """
    size = len(segments)
    ages = np.arange(size - 1, dtype=np.intp)
    survival = np.concatenate(([0.0], np.cumsum(hazard.log_survival_step(ages))))
    duration_mass = survival[:-1] + hazard.log_hazard(ages)
    first_mass, first_tail = (
        (duration_mass, float(survival[-1])) if first is None else first
    )
    suffix = np.empty(size, dtype=np.float64)
    suffix[-1] = segments[-1, -1]
    summed = np.empty((), dtype=np.float64)
    for start in range(size - 2, -1, -1):
        span = size - start - 1
        mass = first_mass if start == 0 else duration_mass
        # The last segment need only last long enough to emit the final sample.
        tail = first_tail if start == 0 else survival[span]
        complete = segments[start, start:-1] + mass[:span] + suffix[start + 1 :]
        final = segments[start, -1] + tail
        np.logaddexp.reduce(complete, out=summed)
        suffix[start] = np.logaddexp(summed, final)
    return float(suffix[0])


def _log_evidence_device(
    segments: _FloatArray, hazard: Hazard, device_age: int
) -> float:
    """Sum all segmentations when the hazard reads the device age.

    A segment from sample ``s`` to ``e`` that ends in a change has prior
    weight ``prod(1 - H(a_j), j = s..e-1) * H(a_e)``, where ``a_j`` is the
    device age of sample ``j``. The last segment omits the final factor.
    Survival is summed forward from each start rather than by differencing
    cumulative sums, which stay exact only while they are finite.
    """
    size = len(segments)
    ages = device_age + np.arange(size - 1, dtype=np.intp)
    log_change = hazard.log_hazard(ages)
    log_stay = hazard.log_survival_step(ages)
    suffix = np.empty(size, dtype=np.float64)
    suffix[-1] = segments[-1, -1]
    summed = np.empty((), dtype=np.float64)
    for start in range(size - 2, -1, -1):
        # Survival beyond float64 range is zero mass, a log of minus infinity.
        with np.errstate(over="ignore"):
            stay = np.concatenate(([0.0], np.cumsum(log_stay[start:])))
        complete = (
            segments[start, start:-1]
            + stay[:-1]
            + log_change[start:]
            + suffix[start + 1 :]
        )
        final = segments[start, -1] + stay[-1]
        np.logaddexp.reduce(complete, out=summed)
        suffix[start] = np.logaddexp(summed, final)
    return float(suffix[0])


def _duration_log_likelihood(
    complete: NDArray[np.int64], censored: NDArray[np.int64], hazard: WeibullHazard
) -> float:
    ages = np.concatenate((complete - 1, censored))
    positive = ages > 0
    with np.errstate(over="ignore", under="ignore"):
        log_survival = -np.exp(
            hazard.shape * (np.log(ages[positive]) - math.log(hazard.scale))
        )
    return float(log_survival.sum() + hazard.log_hazard(complete - 1).sum())


def _search_bounds(length: int) -> _Bounds:
    return [
        (math.log(0.001), math.log(max(1e5, 1000.0 * length))),
        (math.log(0.02), math.log(100)),
    ]


def _weibull(parameters: _FloatArray) -> WeibullHazard:
    return WeibullHazard(
        math.exp(parameters[0]),
        math.exp(parameters[1]) if parameters.size == 2 else 1.0,
    )


def _optimize(
    objective: _Objective, starts: list[tuple[float, ...]], bounds: _Bounds
) -> tuple[OptimizeResult, _FloatArray, bool, str]:
    fits = [
        minimize(
            objective,
            np.log(start),
            method="L-BFGS-B",
            jac="3-point",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-6},
        )
        for start in starts
    ]
    finite = [fit for fit in fits if math.isfinite(float(fit.fun))]
    if not finite:
        raise FloatingPointError("could not evaluate a finite hazard fit")
    result = min(finite, key=lambda fit: float(fit.fun))
    parameters = np.asarray(result.x, dtype=np.float64)
    on_bound = any(
        min(abs(x - lower), abs(x - upper)) <= 1e-5
        for x, (lower, upper) in zip(parameters, bounds, strict=True)
    )
    message = str(result.message)
    if on_bound:
        message += "; estimate reached a search bound"
    return result, parameters, bool(result.success) and not on_bound, message


def _log_parameter_covariance(
    objective: _Objective, center: _FloatArray
) -> _FloatArray | None:
    """Invert the observed negative-log-likelihood Hessian on the log scale."""
    steps = np.finfo(np.float64).eps ** 0.25 * (1 + np.abs(center))
    shifts = np.diag(steps)
    baseline = objective(center)
    hessian = np.empty((center.size, center.size), dtype=np.float64)
    for i, dx in enumerate(shifts):
        hessian[i, i] = (
            objective(center + dx) - 2 * baseline + objective(center - dx)
        ) / steps[i] ** 2
        for j in range(i):
            dy = shifts[j]
            cross = (
                objective(center + dx + dy)
                - objective(center + dx - dy)
                - objective(center - dx + dy)
                + objective(center - dx - dy)
            )
            hessian[i, j] = hessian[j, i] = cross / (4 * steps[i] * steps[j])
    if not np.isfinite(hessian).all():
        return None
    eigenvalues = np.linalg.eigvalsh(hessian)
    if eigenvalues[0] <= np.finfo(np.float64).eps ** 0.5 * max(1, eigenvalues[-1]):
        return None
    covariance: _FloatArray = np.linalg.inv(hessian)
    return covariance


def _weibull_estimates(
    hazard: WeibullHazard, log_covariance: _FloatArray | None
) -> tuple[dict[str, float], dict[str, float] | None]:
    estimates = {"scale": hazard.scale, "shape": hazard.shape}
    errors = (
        None
        if log_covariance is None
        else {
            name: estimate * math.sqrt(float(variance))
            for (name, estimate), variance in zip(
                estimates.items(), np.diag(log_covariance), strict=True
            )
        }
    )
    return estimates, errors


def _log_wald_intervals(
    estimates: dict[str, float], log_covariance: _FloatArray | None, level: float
) -> _Intervals | None:
    """Map ``log(estimate) +/- z * se`` back to the parameter scale."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if log_covariance is None:
        return None
    quantile = float(ndtri(0.5 + 0.5 * level))
    widths = quantile * np.sqrt(np.diag(log_covariance))
    return {
        name: (estimate * math.exp(-float(width)), estimate * math.exp(float(width)))
        for (name, estimate), width in zip(estimates.items(), widths, strict=True)
    }
