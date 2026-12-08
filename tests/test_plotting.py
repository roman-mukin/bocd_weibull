"""Headless checks for the optional run-length heatmap."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from bocd_weibull import BOCD, ConstantHazard, GaussianUnknownMean
from bocd_weibull.plotting import plot_run_length_posterior


def test_heatmap_aligns_run_length_and_observation_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    plt = pytest.importorskip("matplotlib.pyplot")
    colors = pytest.importorskip("matplotlib.colors")
    detector = BOCD(GaussianUnknownMean(0, 1, 1), ConstantHazard(10))
    history = detector.detect([0.1, 2.5, 2.1])
    figure, ax = plt.subplots()
    try:
        assert plot_run_length_posterior(history, ax=ax) is ax
        image = ax.images[0]
        values = image.get_array()
        assert values.shape == (3, 3)
        assert image.origin == "lower"
        assert_allclose(image.get_extent(), [0.5, 3.5, -0.5, 2.5])
        assert_allclose(values[:, -1], history[-1].run_length_posterior)
        assert np.ma.getmaskarray(values)[1:, 0].all()
        assert ax.get_xlabel() == "Observation"
        assert ax.get_ylabel() == "Run length"
        # A diffuse posterior is invisible on a linear scale, so log is default.
        assert isinstance(image.norm, colors.LogNorm)
        assert (image.norm.vmin, image.norm.vmax) == (1e-6, 1.0)
    finally:
        plt.close(figure)

    figure, ax = plt.subplots()
    try:
        plot_run_length_posterior(history, ax=ax, log_scale=False)
        norm = ax.images[0].norm
        assert not isinstance(norm, colors.LogNorm)
        assert (norm.vmin, norm.vmax) == (0.0, 1.0)
    finally:
        plt.close(figure)


def test_heatmap_requires_a_snapshot_and_a_valid_floor() -> None:
    with pytest.raises(ValueError, match="at least one"):
        plot_run_length_posterior([])
    step = BOCD(GaussianUnknownMean(0, 1, 1), ConstantHazard(10)).update(0.0)
    with pytest.raises(ValueError, match="min_probability"):
        plot_run_length_posterior([step], min_probability=0.0)


def test_core_import_and_optional_dependency_error_without_matplotlib(
    tmp_path: Path,
) -> None:
    script = """
from builtins import __import__ as original_import
import builtins

def import_without_plotting(name, *args, **kwargs):
    if name.split('.')[0] == 'matplotlib':
        raise ModuleNotFoundError('matplotlib unavailable', name='matplotlib')
    return original_import(name, *args, **kwargs)

builtins.__import__ = import_without_plotting
from bocd_weibull import BOCD, ConstantHazard, PoissonGamma
from bocd_weibull.plotting import plot_run_length_posterior

step = BOCD(PoissonGamma(1, 1), ConstantHazard(5)).update(1)
try:
    plot_run_length_posterior([step])
except ImportError as error:
    assert 'bocd_weibull[plot]' in str(error)
else:
    raise AssertionError('expected an optional dependency error')
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)
