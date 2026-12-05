"""Bayesian online change-point detection with an age-dependent Weibull hazard."""

from .hazards import ConstantHazard, Hazard, WeibullHazard
from .models import GaussianUnknownMean, NormalGamma, ObservationModel, PoissonGamma

__all__ = [
    "ConstantHazard",
    "GaussianUnknownMean",
    "Hazard",
    "NormalGamma",
    "ObservationModel",
    "PoissonGamma",
    "WeibullHazard",
    "__version__",
]

__version__ = "0.1.0"
