"""Bayesian online change-point detection with an age-dependent Weibull hazard."""

from .hazards import ConstantHazard, Hazard, WeibullHazard

__all__ = ["ConstantHazard", "Hazard", "WeibullHazard", "__version__"]

__version__ = "0.1.0"
