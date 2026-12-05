"""Bayesian online change-point detection with an age-dependent Weibull hazard."""

from .detector import BOCPD, StepResult, bocd
from .hazards import ConstantHazard, Hazard, WeibullHazard
from .models import GaussianUnknownMean, NormalGamma, ObservationModel, PoissonGamma

__all__ = [
    "BOCPD",
    "ConstantHazard",
    "GaussianUnknownMean",
    "Hazard",
    "NormalGamma",
    "ObservationModel",
    "PoissonGamma",
    "StepResult",
    "WeibullHazard",
    "__version__",
    "bocd",
]

__version__ = "0.1.0"
