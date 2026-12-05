"""Bayesian online change-point detection with an age-dependent Weibull hazard."""

from .detector import BOCPD, StepResult, bocd
from .fit import (
    HazardFitResult,
    WeibullDurationFitResult,
    fit_hazard,
    fit_weibull_durations,
)
from .hazards import ConstantHazard, Hazard, WeibullHazard
from .models import GaussianUnknownMean, NormalGamma, ObservationModel, PoissonGamma

__all__ = [
    "BOCPD",
    "ConstantHazard",
    "GaussianUnknownMean",
    "Hazard",
    "HazardFitResult",
    "NormalGamma",
    "ObservationModel",
    "PoissonGamma",
    "StepResult",
    "WeibullDurationFitResult",
    "WeibullHazard",
    "__version__",
    "bocd",
    "fit_hazard",
    "fit_weibull_durations",
]

__version__ = "0.1.0"
