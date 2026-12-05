"""Optional plots for detector output."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from .detector import StepResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def plot_run_length_posterior(
    history: Sequence[StepResult], *, ax: Axes | None = None
) -> Axes:
    """Draw the run-length posterior across observations.

    Parameters
    ----------
    history : sequence of StepResult
        Nonempty series of posterior snapshots, such as the result of ``detect``.
    ax : matplotlib.axes.Axes or None, optional
        Target axes. A new figure is created by default.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the posterior heatmap.

    Notes
    -----
    The horizontal axis counts observations starting with one. The vertical
    axis is run length. Missing states outside a snapshot are left blank.
    Install the ``plot`` extra to use this function.
    """
    if not history:
        raise ValueError("history must contain at least one posterior snapshot")
    if ax is None:
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            raise ImportError(
                "install bocd_weibull[plot] to draw a posterior heatmap"
            ) from error
        _, ax = plt.subplots()
    rows = max(step.run_length_posterior.size for step in history)
    values = np.full((rows, len(history)), np.nan, dtype=np.float64)
    for column, step in enumerate(history):
        posterior = step.run_length_posterior
        values[: posterior.size, column] = posterior
    image = ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.5, len(history) + 0.5, -0.5, rows - 0.5),
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    ax.set(xlabel="Observation", ylabel="Run length")
    figure = ax.get_figure()
    if figure is not None:
        figure.colorbar(image, ax=ax, label="Posterior probability")
    return ax
