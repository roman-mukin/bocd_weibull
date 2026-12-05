"""Smoke tests for the installed package."""

from importlib.metadata import version

import bocd_weibull


def test_import_version_matches_distribution_metadata() -> None:
    assert bocd_weibull.__version__ == version("bocd_weibull")
