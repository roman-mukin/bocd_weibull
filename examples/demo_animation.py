"""Detect late degradation of a reliable device, with and without its lifetime model.

A highly reliable device rarely starts to degrade early in life. Its
lifetime model, here a Weibull law for the age at which degradation starts,
says so. BOCD that uses this law as its hazard on the device clock expects
almost no change while the device is new and more and more as it ages. The
3-sigma rule, CUSUM and BOCD with a constant hazard treat every age alike.

The simulated device is healthy until age ``ONSET`` and its mean then drifts
upward by ``RATE`` noise standard deviations per sample. By that age the
lifetime model gives degradation a higher probability than a constant
hazard with the same mean onset age. Every detector reads the same signal,
standardized with the first ``BASELINE`` samples, and uses a threshold that
gives it a 5% probability of an alarm before the onset when the onset age
follows the lifetime model. The thresholds, and the delays shown for 200
devices with the same onset age, come from ``benchmarks/onset/lifetime.py``.
The seed gives the first device on which every detector's delay lies within
the interquartile range of that study.

Without options the script prints each detector's alarm. ``--png`` saves a
figure of the device's whole life and ``--gif`` an animation. Both need the
``plot`` extra.
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bocd_weibull import BOCD, ConstantHazard, GaussianUnknownMean, WeibullHazard

# --8<-- [start:settings]
SCALE, SHAPE = 1800.0, 4.0  # Weibull law of the onset age, in samples.
MEAN_ONSET = SCALE * math.gamma(1 + 1 / SHAPE)  # About 1632 samples.
BASELINE = 100  # Healthy samples that estimate the healthy level.
ONSET = 2000  # Age of the first degraded sample.
RATE = 0.005  # Drift after the onset, in noise sd per sample.
END_SD = 3.0  # The simulation stops when the drift reaches this many sd.
SEED = 0
# Each threshold gives a 5% probability of an alarm before the onset when
# the onset age follows the lifetime model. BOCD alarms on the probability
# of a change after the baseline.
THRESHOLDS = {
    "3σ rule": 4.153,
    "CUSUM": 10.281,
    "BOCD, constant hazard": 0.93770,
    "BOCD, Weibull hazard": 0.90199,
}
# --8<-- [end:settings]

# Delay from the onset to the alarm over 200 simulated devices with the same
# onset age and drift, as (lower quartile, median, upper quartile), from the
# fixed onset ages in benchmarks/onset/results/lifetime.md.
STUDY_DELAYS = {
    "3σ rule": (286, 361, 431),
    "CUSUM": (116, 146, 171),
    "BOCD, constant hazard": (112, 126, 143),
    "BOCD, Weibull hazard": (91, 110, 128),
}

# Light-mode chart tokens. The detector colours are slots 1-4 of the
# reference palette, validated for colour vision deficiency; the marker
# shapes and labels carry identity as well.
SURFACE, INK, INK_SECONDARY = "#ffffff", "#191919", "#666666"
GRID, AXIS, FAINT, ZOOM = "#e7e7e7", "#c2c2c2", "#b4b4b4", "#f3f3f3"
STYLE = {
    "BOCD, Weibull hazard": ("#257de0", "o"),
    "3σ rule": ("#f47230", "s"),
    "CUSUM": ("#00b894", "^"),
    "BOCD, constant hazard": ("#f2a600", "D"),
}
LEAD = 250  # Samples before the onset shown in the zoomed panel.

_Float = NDArray[np.float64]


@dataclass(frozen=True)
class Alarm:
    """One detector's statistic, alarm and reported onset, as device ages."""

    name: str
    statistic: _Float  # One value per sample, NaN during the baseline.
    age: int | None  # First sample whose statistic exceeds the threshold.
    onset: int | None
    interval: tuple[int, int] | None = None  # BOCD's 90% interval for the onset.


@dataclass(frozen=True)
class Demo:
    onset: int  # Age of the first degraded sample.
    mean: _Float
    data: _Float
    alarms: list[Alarm]

    @property
    def size(self) -> int:
        return self.data.size


# --8<-- [start:detectors]
def standardize(data: _Float) -> _Float:
    healthy = data[:BASELINE]
    return (data - healthy.mean()) / healthy.std(ddof=1)


def first_above(statistic: _Float, threshold: float) -> int | None:
    with np.errstate(invalid="ignore"):  # NaN during the baseline.
        above = np.flatnonzero(statistic > threshold)
    return int(above[0]) if above.size else None


def three_sigma(z: _Float) -> Alarm:
    statistic = np.where(np.arange(z.size) >= BASELINE, z, np.nan)
    age = first_above(statistic, THRESHOLDS["3σ rule"])
    # The 3-sigma rule can only report its alarm as the onset.
    return Alarm("3σ rule", statistic, age, age)


def cusum(z: _Float) -> Alarm:
    # Page's one-sided CUSUM. The reference value k = 1/2 is the textbook
    # choice, aimed at a shift of one noise sd; the threshold assumes it.
    k = 0.5
    statistic = np.full(z.size, np.nan)
    level = 0.0
    for age in range(BASELINE, z.size):
        level = max(0.0, level + z[age] - k)
        statistic[age] = level
    age = first_above(statistic, THRESHOLDS["CUSUM"])
    if age is None:
        return Alarm("CUSUM", statistic, None, None)
    # The onset estimate is the sample after the CUSUM last left zero.
    zeros = np.flatnonzero(statistic[BASELINE:age] == 0)
    onset = BASELINE + (int(zeros[-1]) + 1 if zeros.size else 0)
    return Alarm("CUSUM", statistic, age, onset)


def bocd(z: _Float, hazard: Any, clock: str, name: str) -> Alarm:
    model = GaussianUnknownMean(mu0=0, prior_variance=9, observation_variance=1)
    detector = BOCD(model, hazard, clock=clock)
    statistic = np.full(z.size, np.nan)
    age_at_alarm = onset = interval = None
    for age, value in enumerate(z):
        step = detector.update(value)
        if age < BASELINE:
            continue
        # A change after the baseline means that the current segment began
        # at age BASELINE or later, so its run length is at most this window.
        window = age - BASELINE + 1
        statistic[age] = step.recent_change_probability(window)
        if age_at_alarm is None and statistic[age] > THRESHOLDS[name]:
            age_at_alarm = age
            onset, interval = dated_start(step.run_length_posterior[:window], age)
    return Alarm(name, statistic, age_at_alarm, onset, interval)


def dated_start(weights: _Float, age: int) -> tuple[int, tuple[int, int]]:
    """Median and 90% interval of the segment start, given a change."""
    # Run length r puts the start at age - r; cumulate from the earliest start.
    starts = age - np.arange(weights.size)[::-1]
    cumulative = np.cumsum(weights[::-1]) / weights.sum()
    median, low, high = (
        int(starts[np.searchsorted(cumulative, q)]) for q in (0.5, 0.05, 0.95)
    )
    return median, (low, high)


def simulate() -> Demo:
    rng = np.random.default_rng(SEED)
    drift = RATE * np.arange(1, math.ceil(END_SD / RATE) + 1)
    mean = np.concatenate((np.zeros(ONSET), drift))
    data = mean + rng.normal(size=mean.size)

    z = standardize(data)
    alarms = [
        three_sigma(z),
        cusum(z),
        bocd(z, ConstantHazard(MEAN_ONSET), "run_length", "BOCD, constant hazard"),
        bocd(z, WeibullHazard(SCALE, SHAPE), "device", "BOCD, Weibull hazard"),
    ]
    return Demo(ONSET, mean, data, alarms)


# --8<-- [end:detectors]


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


def _grid(ax: Any, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


class Panels:
    """Every panel of the figure, drawn up to a given device age."""

    def __init__(self, fig: Any, demo: Demo) -> None:
        self.demo = demo
        n = demo.size
        self.zoom = (demo.onset - LEAD, n - 1)
        slots = fig.add_gridspec(
            3,
            2,
            width_ratios=(1.75, 1),
            height_ratios=(1.05, 1, 1.15),
            left=0.115,
            right=0.985,
            top=0.82,
            bottom=0.075,
            hspace=0.62,
            wspace=0.2,
        )
        self._signal(fig.add_subplot(slots[0, 0]))
        self._probability(fig.add_subplot(slots[1, 0], sharex=self.signal_ax))
        self._lanes(fig.add_subplot(slots[2, 0]))
        self._prior(fig.add_subplot(slots[0:2, 1]))
        self._study(fig.add_subplot(slots[2, 1]))

    def _signal(self, ax: Any) -> None:
        demo = self.demo
        self.signal_ax = ax
        _grid(ax)
        ax.set_title("Health indicator of one device")
        ax.axvspan(*self.zoom, color=ZOOM, zorder=0)
        (self.data_line,) = ax.plot([], [], color=FAINT, linewidth=0.7)
        (self.mean_line,) = ax.plot([], [], color=INK, linewidth=1.6)
        self.onset_line = ax.axvline(
            demo.onset, color=INK, linestyle="--", linewidth=1, visible=False
        )
        self.onset_text = ax.text(
            demo.onset - 15,
            5.6,
            "degradation starts",
            ha="right",
            va="top",
            fontsize=8,
            color=INK,
            visible=False,
        )
        self.age_text = ax.text(
            1.0, 1.04, "", transform=ax.transAxes, ha="right", va="bottom"
        )
        ax.set_xlim(0, demo.size - 1)
        ax.set_ylim(-4.2, 6)
        ax.set_ylabel("Noise sd")
        ax.tick_params(labelbottom=False)

    def _probability(self, ax: Any) -> None:
        self.prob_ax = ax
        _grid(ax)
        ax.set_title("BOCD: probability that degradation has started")
        self.prob_lines = {}
        labels = {
            "BOCD, constant hazard": "constant hazard",
            "BOCD, Weibull hazard": "Weibull hazard, device clock",
        }
        for name, label in labels.items():
            colour, _ = STYLE[name]
            ax.axhline(THRESHOLDS[name], color=colour, linewidth=1, linestyle=":")
            (self.prob_lines[name],) = ax.plot(
                [], [], color=colour, linewidth=2, label=label
            )
        ax.plot(
            [],
            [],
            color=INK_SECONDARY,
            linewidth=1,
            linestyle=":",
            label="threshold",
        )
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), ncols=3)
        self.prob_onset = ax.axvline(
            self.demo.onset, color=INK, linestyle="--", linewidth=1, visible=False
        )
        ax.axvspan(*self.zoom, color=ZOOM, zorder=0)
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("Device age (samples)")

    def _lanes(self, ax: Any) -> None:
        demo = self.demo
        self.lanes_ax = ax
        _grid(ax, "x")
        ax.set_facecolor(ZOOM)
        ax.set_title("Alarm (filled) and reported onset (open), zoomed")
        names = [alarm.name for alarm in demo.alarms]
        self.rows = {name: len(names) - i for i, name in enumerate(names)}
        ax.set_yticks(list(self.rows.values()), names, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(0.4, len(names) + 0.6)
        ax.set_xlim(*self.zoom)
        ax.set_xlabel("Device age (samples)")
        self.lane_onset = ax.axvline(
            demo.onset, color=INK, linestyle="--", linewidth=1, visible=False
        )
        self.now_line = ax.axvline(self.zoom[0], color=INK_SECONDARY, linewidth=0.8)
        self.lane_artists: dict[str, list[Any]] = {}
        for alarm in demo.alarms:
            colour, marker = STYLE[alarm.name]
            y = self.rows[alarm.name]
            artists = []
            if alarm.interval is not None:
                (band,) = ax.plot(
                    alarm.interval,
                    [y, y],
                    color=colour,
                    alpha=0.3,
                    linewidth=9,
                    solid_capstyle="butt",
                )
                artists.append(band)
            if alarm.age is not None and alarm.age < self.zoom[0]:
                note = ax.text(
                    self.zoom[0] + 8,
                    y,
                    f"false alarm at age {alarm.age}",
                    va="center",
                    fontsize=8,
                    color=INK,
                )
                artists.append(note)
            elif alarm.age is not None and alarm.onset is not None:
                (link,) = ax.plot(
                    [alarm.onset, alarm.age], [y, y], color=colour, linewidth=1.2
                )
                (start,) = ax.plot(
                    alarm.onset,
                    y,
                    marker,
                    markerfacecolor=SURFACE,
                    markeredgecolor=colour,
                    markersize=8,
                    markeredgewidth=1.5,
                )
                (end,) = ax.plot(
                    alarm.age, y, marker, color=colour, markersize=8, markeredgewidth=0
                )
                delay = ax.text(
                    alarm.age + 14,
                    y,
                    f"+{alarm.age - demo.onset}",
                    va="center",
                    fontsize=8,
                    color=INK,
                )
                artists += [link, start, end, delay]
            for artist in artists:
                artist.set_visible(False)
            self.lane_artists[alarm.name] = artists

    def _prior(self, ax: Any) -> None:
        demo = self.demo
        self.prior_ax = ax
        _grid(ax)
        ax.set_title("Prior: probability that degradation\nhas started by this age")
        ages = np.arange(demo.size)
        self.weibull = 1 - np.exp(-((ages / SCALE) ** SHAPE))
        self.constant = 1 - (1 - 1 / MEAN_ONSET) ** ages
        ax.plot(ages, self.weibull, color=STYLE["BOCD, Weibull hazard"][0], lw=2)
        ax.plot(ages, self.constant, color=STYLE["BOCD, constant hazard"][0], lw=2)
        # The Weibull curve is the lifetime model; point at it from open space.
        ax.annotate(
            f"Weibull lifetime model\n(scale {SCALE:g}, shape {SHAPE:g})",
            xy=(1550, 1 - math.exp(-((1550 / SCALE) ** SHAPE))),
            xytext=(2560, 0.12),
            ha="right",
            fontsize=8,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": INK_SECONDARY, "linewidth": 0.8},
        )
        ax.text(
            120,
            0.58,
            f"constant hazard,\nsame mean onset age ({MEAN_ONSET:.0f})",
            fontsize=8,
            color=INK,
        )
        self.prior_now = ax.axvline(0, color=INK_SECONDARY, linewidth=0.8)
        self.prior_dots = ax.scatter(
            [0, 0],
            [0, 0],
            s=36,
            color=[
                STYLE[n][0] for n in ("BOCD, Weibull hazard", "BOCD, constant hazard")
            ],
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
        )
        self.prior_onset = ax.axvline(
            demo.onset, color=INK, linestyle="--", linewidth=1, visible=False
        )
        # Both priors at the onset: the lifetime model's is the higher one.
        weibull, constant = self.weibull[demo.onset], self.constant[demo.onset]
        self.prior_values = [
            ax.text(demo.onset - 30, weibull + 0.015, f"{weibull:.2f}", ha="right"),
            ax.text(demo.onset + 30, constant - 0.02, f"{constant:.2f}", va="top"),
        ]
        for text in self.prior_values:
            text.set(fontsize=8, fontweight="bold", color=INK, visible=False)
        ax.set_xlim(0, demo.size - 1)
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("Device age (samples)")

    def _study(self, ax: Any) -> None:
        self.study_ax = ax
        _grid(ax, "x")
        ax.set_title(f"Median delay over 200 devices, onset at age {ONSET}")
        names = list(STUDY_DELAYS)
        for i, name in enumerate(names):
            y = len(names) - i
            low, median, high = STUDY_DELAYS[name]
            colour, marker = STYLE[name]
            ax.plot([low, high], [y, y], color=colour, linewidth=2)
            ax.plot(median, y, marker, color=colour, markersize=8)
            ax.text(high + 12, y, f"{median}", va="center", fontsize=8, color=INK)
        # The rows line up with the alarm lanes on the left, in the same order.
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(0.4, len(names) + 0.6)
        ax.set_xlim(0, 480)
        ax.set_xlabel("Samples from onset to alarm (median and IQR)")

    def show(self, t: int) -> None:
        """Draw everything the detectors know after the sample at age ``t``."""
        demo = self.demo
        ages = np.arange(t + 1)
        self.data_line.set_data(ages, demo.data[: t + 1])
        self.mean_line.set_data(ages, demo.mean[: t + 1])
        started = t >= demo.onset
        for line in (self.onset_line, self.prob_onset, self.lane_onset):
            line.set_visible(started)
        self.onset_text.set_visible(started)
        for alarm in demo.alarms:
            if alarm.name in self.prob_lines:
                self.prob_lines[alarm.name].set_data(ages, alarm.statistic[: t + 1])
            shown = alarm.age is not None and alarm.age <= t
            for artist in self.lane_artists[alarm.name]:
                artist.set_visible(shown)
        self.now_line.set_xdata([max(t, self.zoom[0])] * 2)
        self.now_line.set_visible(t >= self.zoom[0])
        self.prior_now.set_xdata([t, t])
        self.prior_dots.set_offsets([[t, self.weibull[t]], [t, self.constant[t]]])
        self.prior_onset.set_visible(started)
        for text in self.prior_values:
            text.set_visible(started)
        status = f"degrading for {t - demo.onset + 1} samples" if started else "healthy"
        self.age_text.set_text(f"Device age {t}: {status}")


def _titles(fig: Any) -> None:
    fig.text(
        0.012,
        0.965,
        "Late degradation of a reliable device: BOCD with its lifetime model",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.012,
        0.94,
        f"Lifetime model: the age at which degradation starts follows a Weibull "
        f"law (scale {SCALE:g}, shape {SHAPE:g}). This device starts to degrade "
        f"at age {ONSET}, after which its mean drifts {RATE:g} noise sd per "
        f"sample.\nEach detector's threshold gives it a 5% chance of a false "
        f"alarm before an onset drawn from the lifetime model. Simulated data, "
        f"seed {SEED}.",
        fontsize=8.5,
        color=INK_SECONDARY,
        va="top",
        linespacing=1.5,
    )


def _frames(demo: Demo, stride: int) -> list[int]:
    """Coarse frames through the healthy life, fine ones near the onset."""
    coarse = np.arange(BASELINE, demo.onset - LEAD, 8 * stride)
    fine = np.arange(demo.onset - LEAD, demo.size, stride)
    return [*coarse.tolist(), *fine.tolist(), demo.size - 1]


def save_figure(demo: Demo, path: Path) -> None:
    """Save the panels after the last sample."""
    plt = _pyplot()
    fig = plt.figure(figsize=(12.5, 7.5))
    panels = Panels(fig, demo)
    panels.show(demo.size - 1)
    _titles(fig)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_animation(demo: Demo, path: Path, stride: int, fps: int) -> None:
    """Save an animation of the detectors following the device's life."""
    from PIL import Image

    plt = _pyplot()
    fig = plt.figure(figsize=(12.5, 7.5), dpi=96)
    panels = Panels(fig, demo)
    _titles(fig)
    images = []
    for t in _frames(demo, stride):
        panels.show(t)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)

    # A GIF frame holds 256 colours. One palette for every frame, taken from
    # the last frame plus swatches of the detector colours, keeps the colours
    # exact and stable; a palette per frame can merge two detector colours.
    swatches = Image.new("RGB", (len(STYLE) * 40, 40))
    for i, (colour, _) in enumerate(STYLE.values()):
        swatches.paste(colour, (40 * i, 0, 40 * (i + 1), 40))
    last = images[-1]
    sample = Image.new("RGB", (last.width + swatches.width, last.height), SURFACE)
    sample.paste(last, (0, 0))
    sample.paste(swatches, (last.width, 0))
    palette = sample.quantize(colors=256, dither=Image.Dither.NONE)
    frames = [
        image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images
    ]
    frames += [frames[-1]] * (3 * fps)  # Hold the final frame.
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=1000 // fps, loop=0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, help="save a figure of the whole life")
    parser.add_argument("--gif", type=Path, help="save an animation here")
    parser.add_argument(
        "--stride", type=int, default=6, help="samples per frame near the onset"
    )
    parser.add_argument("--fps", type=int, default=12, help="animation frame rate")
    args = parser.parse_args()

    demo = simulate()
    print(f"Degradation starts at device age {demo.onset}")
    for alarm in demo.alarms:
        if alarm.age is None:
            print(f"{alarm.name}: no alarm")
            continue
        line = (
            f"{alarm.name}: alarm at age {alarm.age}, "
            f"{alarm.age - demo.onset} samples after the onset"
        )
        if alarm.interval is not None:
            low, high = alarm.interval
            line += f"; onset dated to age {alarm.onset} (90% interval {low}-{high})"
        print(line)
    if args.png is not None:
        save_figure(demo, args.png)
    if args.gif is not None:
        save_animation(demo, args.gif, args.stride, args.fps)


if __name__ == "__main__":
    main()
