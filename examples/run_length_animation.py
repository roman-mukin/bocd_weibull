"""Show how BOCD follows the run length of a stream, sample by sample.

The stream has Gaussian segments whose lengths come from the discrete Weibull
law that the detector also uses. Without options the script prints the true
changes and the alerts. ``--png`` saves a summary of the whole stream and
``--gif`` an animation that also shows the current run-length posterior and
the forecast of the next change. Both need the ``plot`` extra.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bocd_weibull import BOCD, GaussianUnknownMean, WeibullHazard, time_to_next_change

# --8<-- [start:settings]
SEED = 27
SCALE, SHAPE = 60.0, 3.0  # Weibull segment lengths with a rising hazard.
NOISE = 1.0
MAX_RUN_LENGTH = 150
WINDOW, THRESHOLD = 10, 0.9
HORIZON = 80  # Forecast steps shown in the animation.
SOON = 20  # Forecast steps summed into the printed probability.
AGES_SHOWN = 100  # Run lengths shown in the animation's posterior panel.
# --8<-- [end:settings]

# Light-mode chart tokens. Blue marks what the detector infers; orange marks
# the simulation's ground truth.
SURFACE, INK, INK_SECONDARY = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
MODEL, MODEL_LIGHT, TRUTH = "#257de0", "#b6d5f8", "#f47230"
RAMP = (
    "#ffffff",
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
)
FLOOR = 1e-6  # Lowest probability on the logarithmic colour scale.

_Float = NDArray[np.float64]
_Int = NDArray[np.intp]


@dataclass(frozen=True)
class Demo:
    """Simulated stream, its ground truth, and the detector's output."""

    data: _Float
    true_mean: _Float
    true_starts: _Int
    posterior: _Float  # Shape (MAX_RUN_LENGTH + 1, n); column t is P(r_t | x_1..t).
    alert_probability: _Float
    alerts: _Int  # Samples at which the alert statistic crosses the threshold.
    estimated_starts: _Int  # Segment start dated at each alert.
    forecasts: _Float  # Row t is the next-change PMF after sample t.

    @property
    def size(self) -> int:
        return self.data.size

    def true_run_length(self, t: int) -> int:
        """Number of earlier samples in the true segment of sample ``t``."""
        earlier = self.true_starts[self.true_starts <= t]
        return t - int(earlier[-1]) if earlier.size else t

    def steps_to_next_change(self, t: int) -> int | None:
        """Forecast step of the next true change after sample ``t``, if any."""
        later = self.true_starts[self.true_starts > t]
        return int(later[0]) - t if later.size else None


# --8<-- [start:simulate]
def simulate() -> Demo:
    rng = np.random.default_rng(SEED)
    durations = np.ceil(SCALE * rng.weibull(SHAPE, size=5)).astype(int)
    shifts = rng.choice([-1, 1], size=4) * rng.uniform(1.5, 3.0, size=4)
    levels = np.concatenate(([0.0], np.cumsum(shifts)))
    true_mean = np.repeat(levels, durations)
    data = true_mean + rng.normal(0, NOISE, size=true_mean.size)

    detector = BOCD(
        GaussianUnknownMean(mu0=0, prior_variance=9, observation_variance=NOISE**2),
        WeibullHazard(SCALE, SHAPE),
        max_run_length=MAX_RUN_LENGTH,
    )
    posterior = np.zeros((MAX_RUN_LENGTH + 1, data.size))
    probability = np.zeros(data.size)
    forecasts = np.zeros((data.size, HORIZON))
    alerts, starts = [], []
    for t, x in enumerate(data):
        step = detector.update(x)
        posterior[: step.run_length_posterior.size, t] = step.run_length_posterior
        probability[t] = step.recent_change_probability(WINDOW)
        forecasts[t] = time_to_next_change(detector, HORIZON).pmf
        previous = probability[t - 1] if t > 0 else 0.0
        # Alert once, when the probability first rises above the threshold.
        if probability[t] > THRESHOLD and previous <= THRESHOLD:
            alerts.append(t)
            # The most probable recent run length dates the new segment.
            starts.append(t - int(np.argmax(step.run_length_posterior[:WINDOW])))
    return Demo(
        data=data,
        true_mean=true_mean,
        true_starts=np.cumsum(durations)[:-1].astype(np.intp),
        posterior=posterior,
        alert_probability=probability,
        alerts=np.array(alerts, dtype=np.intp),
        estimated_starts=np.array(starts, dtype=np.intp),
        forecasts=forecasts,
    )


# --8<-- [end:simulate]


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")  # The script only writes files.
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )
    return plt


def _grid(ax: Any) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax: Any, handles: list[Any] | None = None) -> None:
    """Put the legend on the title row, right-aligned, clear of the data."""
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncols=len(handles or ax.get_legend_handles_labels()[0]),
        borderaxespad=0.1,
        columnspacing=1.2,
        handlelength=1.6,
    )


class HistoryPanels:
    """Observations, run-length posterior, and alert statistic up to a sample."""

    def __init__(self, fig: Any, slots: Any, demo: Demo) -> None:
        from matplotlib.colors import LinearSegmentedColormap, LogNorm
        from matplotlib.lines import Line2D

        self.demo = demo
        n = demo.size
        samples = np.arange(n)
        top = demo.data.max() + 0.6

        self.data_ax = data_ax = fig.add_subplot(slots[0, 0])
        _grid(data_ax)
        data_ax.set_title("Observations")
        (self.data_line,) = data_ax.plot(
            [], [], color=INK_SECONDARY, linewidth=1, label="observation"
        )
        (self.mean_line,) = data_ax.step(
            samples,
            demo.true_mean,
            where="mid",
            color=TRUTH,
            linewidth=2,
            label="true segment mean",
        )
        self.start_marks = data_ax.scatter(
            [],
            [],
            marker="v",
            s=64,
            color=MODEL,
            edgecolors=SURFACE,
            linewidths=2,
            zorder=3,
            label="estimated segment start",
        )
        data_ax.set_xlim(-0.5, n - 0.5)
        data_ax.set_ylim(demo.data.min() - 0.6, top + 0.6)
        _legend(data_ax)
        self.top = top

        self.heat_ax = heat_ax = fig.add_subplot(slots[1, 0], sharex=data_ax)
        heat_ax.set_title("Run-length posterior P(r_t = r | x_1..t)")
        self.heatmap = heat_ax.imshow(
            np.ma.masked_all(demo.posterior.shape),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(-0.5, n - 0.5, -0.5, MAX_RUN_LENGTH + 0.5),
            cmap=LinearSegmentedColormap.from_list("blue", RAMP),
            norm=LogNorm(vmin=FLOOR, vmax=1.0, clip=True),
        )
        heat_ax.set_ylim(-0.5, AGES_SHOWN + 0.5)
        heat_ax.set_ylabel("Run length r")
        colorbar = fig.colorbar(self.heatmap, cax=fig.add_subplot(slots[1, 1]))
        colorbar.outline.set_visible(False)
        colorbar.set_label("Probability (log scale)")

        self.alert_ax = alert_ax = fig.add_subplot(slots[2, 0], sharex=data_ax)
        _grid(alert_ax)
        alert_ax.set_title(f"Alert: P(new segment within the last {WINDOW} samples)")
        self.change_lines = [
            alert_ax.axvline(s, color=TRUTH, linewidth=1.5, visible=False)
            for s in demo.true_starts
        ]
        alert_ax.axhline(THRESHOLD, color=AXIS, linewidth=1)
        alert_ax.text(
            1,
            THRESHOLD + 0.02,
            f"threshold {THRESHOLD}",
            ha="left",
            va="bottom",
            color=INK_SECONDARY,
            fontsize=8,
        )
        (self.alert_line,) = alert_ax.plot(
            [],
            [],
            color=MODEL,
            linewidth=2,
            solid_capstyle="round",
            label="alert probability",
        )
        self.alert_marks = alert_ax.scatter(
            [],
            [],
            s=64,
            color=MODEL,
            edgecolors=SURFACE,
            linewidths=2,
            zorder=3,
            label="alert",
        )
        alert_ax.set_ylim(-0.02, 1.05)
        alert_ax.set_xlabel("Sample")
        true_change = Line2D([], [], color=TRUTH, linewidth=1.5, label="true change")
        _legend(alert_ax, [self.alert_line, self.alert_marks, true_change])
        for ax in (data_ax, heat_ax):
            ax.tick_params(labelbottom=False)

    def show(self, t: int) -> None:
        demo = self.demo
        samples = np.arange(t + 1)
        self.data_line.set_data(samples, demo.data[: t + 1])
        self.mean_line.set_data(samples, demo.true_mean[: t + 1])
        alerted = demo.alerts <= t
        starts = demo.estimated_starts[alerted]
        self.start_marks.set_offsets(
            np.column_stack((starts, np.full(starts.size, self.top)))
        )
        visible = np.zeros_like(demo.posterior, dtype=bool)
        visible[:, : t + 1] = True
        self.heatmap.set_data(
            np.ma.masked_where(~visible | (demo.posterior < FLOOR), demo.posterior)
        )
        for line, start in zip(self.change_lines, demo.true_starts, strict=True):
            line.set_visible(bool(start <= t))
        self.alert_line.set_data(samples, demo.alert_probability[: t + 1])
        times = demo.alerts[alerted]
        self.alert_marks.set_offsets(
            np.column_stack((times, demo.alert_probability[times]))
        )


class NowPanels:
    """The current run-length posterior and the next-change forecast."""

    def __init__(self, fig: Any, slots: Any, demo: Demo) -> None:
        self.demo = demo
        self.post_ax = post_ax = fig.add_subplot(slots[0])
        _grid(post_ax)
        post_ax.set_title("Run-length posterior now")
        ages = np.arange(AGES_SHOWN + 1)
        self.post_bars = post_ax.bar(ages, np.zeros(ages.size), width=1.0, color=MODEL)
        # Orange vertical lines mark the ground truth, as in the alert panel.
        self.age_line = post_ax.axvline(
            0, color=TRUTH, linewidth=1.5, label="true run length"
        )
        post_ax.set_xlim(-0.5, AGES_SHOWN + 0.5)
        post_ax.set_ylim(0, 1.05)
        post_ax.set_xlabel("Run length r")
        post_ax.set_ylabel("Probability")
        _legend(post_ax)

        self.cast_ax = cast_ax = fig.add_subplot(slots[1])
        _grid(cast_ax)
        cast_ax.set_title("Forecast of the next change")
        steps = np.arange(1, HORIZON + 1)
        # Full blue marks the steps that the printed probability sums.
        colors = np.where(steps <= SOON, MODEL, MODEL_LIGHT)
        self.cast_bars = cast_ax.bar(steps, np.zeros(HORIZON), width=1.0, color=colors)
        self.next_line = cast_ax.axvline(
            0, color=TRUTH, linewidth=1.5, label="true next change"
        )
        self.cast_text = cast_ax.text(
            0.02,
            0.95,
            "",
            transform=cast_ax.transAxes,
            va="top",
            color=INK,
            fontsize=8,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5},
            zorder=4,
        )
        cast_ax.set_xlim(0.5, HORIZON + 0.5)
        cast_ax.set_ylim(0, 1.15 * float(demo.forecasts.max()))
        cast_ax.set_xlabel("Samples ahead")
        cast_ax.set_ylabel("Probability")
        _legend(cast_ax)

    def show(self, t: int) -> None:
        demo = self.demo
        for bar, height in zip(
            self.post_bars, demo.posterior[: AGES_SHOWN + 1, t], strict=True
        ):
            bar.set_height(height)
        self.age_line.set_xdata([demo.true_run_length(t)] * 2)
        pmf = demo.forecasts[t]
        for bar, height in zip(self.cast_bars, pmf, strict=True):
            bar.set_height(height)
        ahead = demo.steps_to_next_change(t)
        self.next_line.set_visible(ahead is not None and ahead <= HORIZON)
        if ahead is not None:
            self.next_line.set_xdata([ahead] * 2)
        self.cast_text.set_text(
            f"P(change within {SOON} samples) = {pmf[:SOON].sum():.2f}"
        )


def _subtitle(fig: Any, y: float) -> None:
    fig.text(
        0.012,
        y,
        f"Gaussian segments with unit noise. Segment lengths follow a discrete "
        f"Weibull law (scale {SCALE:g}, shape {SHAPE:g}), the hazard the detector "
        f"uses. Simulated data, seed {SEED}.",
        color=INK_SECONDARY,
        fontsize=8.5,
    )


def save_summary(demo: Demo, path: Path) -> None:
    """Save the observations, posterior, and alerts for the whole stream."""
    plt = _pyplot()
    fig = plt.figure(figsize=(10, 7.2))
    slots = fig.add_gridspec(
        3,
        2,
        width_ratios=(60, 1),
        height_ratios=(1, 1.3, 1),
        left=0.07,
        right=0.93,
        top=0.89,
        bottom=0.08,
        hspace=0.32,
        wspace=0.03,
    )
    panels = HistoryPanels(fig, slots, demo)
    panels.show(demo.size - 1)
    fig.suptitle(
        "Bayesian online change-point detection with a Weibull hazard",
        x=0.012,
        y=0.975,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    _subtitle(fig, 0.935)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_animation(demo: Demo, path: Path, stride: int, fps: int) -> None:
    """Save an animation of the detector processing the stream."""
    plt = _pyplot()
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(12.5, 7))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.75, 1),
        left=0.055,
        right=0.985,
        top=0.87,
        bottom=0.08,
        wspace=0.16,
    )
    history = HistoryPanels(
        fig,
        outer[0].subgridspec(
            3,
            2,
            width_ratios=(60, 1),
            height_ratios=(1, 1.3, 1),
            hspace=0.32,
            wspace=0.03,
        ),
        demo,
    )
    now = NowPanels(fig, outer[1].subgridspec(2, 1, hspace=0.45), demo)
    title = fig.suptitle(
        "", x=0.012, y=0.975, ha="left", fontsize=12, fontweight="bold"
    )
    _subtitle(fig, 0.925)

    frames = list(range(0, demo.size, stride))
    if frames[-1] != demo.size - 1:
        frames.append(demo.size - 1)
    frames += [demo.size - 1] * (2 * fps)  # Hold the final frame.

    def draw(t: int) -> list[Any]:
        history.show(t)
        now.show(t)
        title.set_text(f"BOCD with a Weibull hazard, after sample {t}")
        return []

    animation = FuncAnimation(fig, draw, frames=frames, blit=False)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=96)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, help="save a summary figure here")
    parser.add_argument("--gif", type=Path, help="save an animation here")
    parser.add_argument(
        "--stride", type=int, default=2, help="samples per animation frame"
    )
    parser.add_argument("--fps", type=int, default=12, help="animation frame rate")
    args = parser.parse_args()

    demo = simulate()
    print(f"True changes at samples {demo.true_starts.tolist()}")
    print(f"Alerts at samples {demo.alerts.tolist()}")
    print(f"Estimated segment starts {demo.estimated_starts.tolist()}")
    if args.png is not None:
        save_summary(demo, args.png)
    if args.gif is not None:
        save_animation(demo, args.gif, args.stride, args.fps)


if __name__ == "__main__":
    main()
