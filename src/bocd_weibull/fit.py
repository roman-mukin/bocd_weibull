"""Estimate hazard parameters and observed-information standard errors."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize  # type: ignore[import-untyped]

from .detector import _nonnegative_integer
from .hazards import ConstantHazard, Hazard, WeibullHazard
from .models import ObservationModel

_FloatArray = NDArray[np.float64]
_Objective = Callable[[_FloatArray], float]
_Bounds = list[tuple[float, float]]


@dataclass(frozen=True)
class HazardFitResult:
    """Empirical-Bayes estimate with standard errors on the parameter scale.

    ``standard_errors`` is ``None`` when the estimate is on a search bound,
    optimization failed, or the observed information is unusable.
    """

    hazard: ConstantHazard | WeibullHazard
    estimates: dict[str, float]
    standard_errors: dict[str, float] | None
    log_evidence: float
    converged: bool
    message: str
    n_iterations: int


@dataclass(frozen=True)
class WeibullDurationFitResult:
    """Discrete duration MLE. Standard errors are on the parameter scale."""

    hazard: WeibullHazard
    estimates: dict[str, float]
    standard_errors: dict[str, float] | None
    log_likelihood: float
    converged: bool
    message: str
    n_iterations: int


def fit_hazard(
    series: Iterable[float],
    model: ObservationModel,
    hazard: Literal["weibull", "constant"] = "weibull",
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

    Returns
    -------
    HazardFitResult
        Fitted hazard, estimates, standard errors, and optimization diagnostics.

    Notes
    -----
    The exact segment likelihood table uses quadratic memory. The numerical
    search uses log scale and log shape, on scale bounds ``[0.001, max(1e5,
    1000 * len(series))]`` and shape bounds ``[0.02, 100]``. Boundary
    solutions are reported as such and have no Hessian standard errors.

    References
    ----------
    Turner, Saatçi and Rasmussen (2009), *Adaptive Sequential Bayesian Change
    Point Detection*. The exact likelihood is evaluated using Fearnhead
    (2006), equations (1)–(3), with a fresh first segment.
    """
    if hazard not in ("weibull", "constant"):
        raise ValueError("hazard must be 'weibull' or 'constant'")
    data = tuple(float(x) for x in series)
    if not data or not all(map(math.isfinite, data)):
        raise ValueError("series must contain finite observations")
    segments = _segment_log_likelihoods(data, model)
    scale = max(1.0, math.sqrt(len(data)))
    bounds = _search_bounds(len(data))

    def objective(parameters: _FloatArray) -> float:
        return -_log_evidence(segments, _weibull(parameters))

    starts: list[tuple[float, ...]] = [
        (scale, 1.0),
        (scale / 2, 0.55),
        (scale * 2, 2.5),
    ]
    if hazard == "constant":
        bounds = bounds[:1]
        starts = [(start[0],) for start in starts]
    result, parameters, converged, message = _optimize(objective, starts, bounds)
    information = _log_parameter_errors(objective, parameters) if converged else None
    fitted_weibull = _weibull(parameters)
    fitted: ConstantHazard | WeibullHazard = fitted_weibull

    if hazard == "constant":
        # d log(lam) / d log(scale) = a / expm1(a), a = 1 / scale.
        reciprocal = 1.0 / fitted_weibull.scale
        lam = -1.0 / math.expm1(-reciprocal)
        estimates = {"lam": lam}
        slope = reciprocal * math.exp(-reciprocal) / -math.expm1(-reciprocal)
        errors = (
            None
            if information is None
            else {"lam": lam * slope * float(information[0])}
        )
        fitted = ConstantHazard(lam)
    else:
        estimates, errors = _weibull_estimates(fitted_weibull, information)
    if errors is None and converged:
        message += "; observed information does not identify standard errors"
    return HazardFitResult(
        fitted,
        estimates,
        errors,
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
        Maximum-likelihood estimate and observed-information standard errors.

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
    information = _log_parameter_errors(objective, parameters) if converged else None
    estimates, errors = _weibull_estimates(fitted, information)
    if errors is None and converged:
        message += "; observed information does not identify standard errors"
    return WeibullDurationFitResult(
        fitted,
        estimates,
        errors,
        -float(result.fun),
        converged,
        message,
        int(result.nit),
    )


def _segment_log_likelihoods(
    data: tuple[float, ...], model: ObservationModel
) -> _FloatArray:
    """Integrate each possible segment by multiplying its conjugate predictives."""
    segments = np.empty((len(data), len(data)), dtype=np.float64)
    prefix = np.array([0.0])
    state = model.reset()
    for end, x in enumerate(data):
        ending_here = prefix + state.log_pred(x)
        segments[end::-1, end] = ending_here
        if end + 1 < len(data):
            state = state.update(x)
            prefix = np.concatenate(([0.0], ending_here))
    return segments


def _log_evidence(segments: _FloatArray, hazard: Hazard) -> float:
    """Sum all segmentations in log space by Fearnhead (2006), Eqs. (2)–(3)."""
    size = len(segments)
    ages = np.arange(size - 1, dtype=np.intp)
    survival = np.concatenate(([0.0], np.cumsum(hazard.log_survival_step(ages))))
    duration_mass = survival[:-1] + hazard.log_hazard(ages)
    suffix = np.empty(size, dtype=np.float64)
    suffix[-1] = segments[-1, -1]
    summed = np.empty((), dtype=np.float64)
    for start in range(size - 2, -1, -1):
        # The last segment need only last long enough to emit the final sample.
        complete = (
            segments[start, start:-1]
            + duration_mass[: size - start - 1]
            + suffix[start + 1 :]
        )
        final = segments[start, -1] + survival[size - start - 1]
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


def _log_parameter_errors(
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
    return np.sqrt(np.diag(np.linalg.inv(hessian)))


def _weibull_estimates(
    hazard: WeibullHazard, log_errors: _FloatArray | None
) -> tuple[dict[str, float], dict[str, float] | None]:
    estimates = {"scale": hazard.scale, "shape": hazard.shape}
    errors = (
        None
        if log_errors is None
        else {
            name: estimate * float(error)
            for (name, estimate), error in zip(
                estimates.items(), log_errors, strict=True
            )
        }
    )
    return estimates, errors
