"""Track the level of a stepped signal with BOCD and with a moving average.

The stream is the one of ``run_length_animation.py``: Gaussian segments with
unit noise whose lengths follow a discrete Weibull law. A moving average of
the last ``WINDOW`` samples gives each of them the same weight, whether or
not they belong to the current segment. BOCD's estimate of the current mean
averages the segment means under every run length, weighted by the
run-length posterior. In effect it averages over the current segment and
starts again after a change, so it needs no window.

Without options the script prints the error of both estimates. ``--png``
saves a figure of the whole stream and ``--gif`` an animation; both need the
``plot`` extra. ``--runs N`` repeats the comparison on N simulated streams
and prints the error at several distances from a change.

References
----------
Adams and MacKay (2007), *Bayesian Online Changepoint Detection*,
arXiv:0710.3742, equation (1) for averaging over the run length.
Murphy (2007), *Conjugate Bayesian Analysis of the Gaussian Distribution*,
equations (19)-(20) for the posterior of a segment mean.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bocd_weibull import BOCD, GaussianUnknownMean, WeibullHazard

SEED = 27  # The stream of run_length_animation.py.
SCALE, SHAPE = 60.0, 3.0  # Weibull segment lengths; BOCD uses the same hazard.
NOISE = 1.0  # Noise standard deviation, known to BOCD.
MU0, PRIOR_VARIANCE = 0.0, 9.0  # Prior of each segment mean.
WINDOW = 10  # Samples in the moving average of the animation.
STUDY_WINDOWS = (5, 10, 20)  # Moving averages compared after a change.
ALL_WINDOWS = range(1, 41)  # Moving averages compared over whole streams.
STUDY_SEED = 1000  # First seed of the streams in the error study.
AFTER = 50  # Samples after a change followed in the error study.
REPORTED_LAGS = (0, 2, 5, 10, 20, 40)  # Lags printed by the error study.

# Light-mode chart tokens. BOCD is blue and the moving average orange,
# slots 1 and 2 of the reference palette; the legends name them as well.
SURFACE, INK, INK_SECONDARY = "#ffffff", "#191919", "#666666"
GRID, AXIS, FAINT = "#e7e7e7", "#c2c2c2", "#b4b4b4"
BOCD_COLOUR, AVERAGE_COLOUR = "#257de0", "#f47230"
LAGS = 80  # Past samples shown in the weight panel.
TOP_WEIGHT = 0.35  # Top of the weight panel; a larger weight is labelled.

_Float = NDArray[np.float64]
_Int = NDArray[np.intp]


def simulate_stream(seed: int) -> tuple[_Float, _Float]:
    """Return the data and the true mean of one stream."""
    rng = np.random.default_rng(seed)
    durations = np.ceil(SCALE * rng.weibull(SHAPE, size=5)).astype(int)
    shifts = rng.choice([-1, 1], size=4) * rng.uniform(1.5, 3.0, size=4)
    levels = np.concatenate(([0.0], np.cumsum(shifts)))
    true_mean = np.repeat(levels, durations)
    return true_mean + rng.normal(0, NOISE, size=true_mean.size), true_mean


def moving_average(data: _Float, window: int) -> _Float:
    """Mean of the last ``window`` samples, or of all samples so far."""
    total = np.concatenate(([0.0], np.cumsum(data)))
    t = np.arange(data.size)
    first = np.maximum(0, t + 1 - window)
    return (total[t + 1] - total[first]) / (t + 1 - first)


def segment_means(data: _Float, t: int) -> tuple[_Float, _Float]:
    """Posterior mean and variance of the segment mean, for each run length.

    Run length ``r`` puts the last ``r + 1`` samples up to ``t`` in the
    current segment. With a ``N(MU0, PRIOR_VARIANCE)`` prior and known noise,
    the segment mean has precision ``1 / PRIOR_VARIANCE + (r + 1) / NOISE**2``
    and mean ``variance * (MU0 / PRIOR_VARIANCE + sum / NOISE**2)``.
    """
    count = np.arange(1, t + 2)
    sums = np.cumsum(data[t::-1])  # Sum of the last r + 1 samples.
    variance = 1 / (1 / PRIOR_VARIANCE + count / NOISE**2)
    return variance * (MU0 / PRIOR_VARIANCE + sums / NOISE**2), variance


def bocd_estimate(data: _Float) -> tuple[_Float, list[_Float]]:
    """BOCD's estimate of the current mean after each sample, and its posteriors.

    The estimate is ``sum_r P(r_t = r | x_1..t) * m_r``: the segment mean
    ``m_r`` under each run length, averaged over the run-length posterior.
    """
    detector = BOCD(
        GaussianUnknownMean(
            mu0=MU0, prior_variance=PRIOR_VARIANCE, observation_variance=NOISE**2
        ),
        WeibullHazard(SCALE, SHAPE),
    )
    estimate = np.empty(data.size)
    posteriors = []
    for t, x in enumerate(data):
        posterior = detector.update(x).run_length_posterior
        means, _ = segment_means(data, t)
        estimate[t] = posterior @ means
        posteriors.append(posterior)
    return estimate, posteriors


def sample_weights(data: _Float, t: int, posterior: _Float) -> _Float:
    """Weight of sample ``t - j`` in BOCD's estimate after sample ``t``, for each j.

    Sample ``t - j`` belongs to the segment under every run length of at
    least ``j``, where it has weight ``variance_r / NOISE**2``. The rest of
    the weight is on the prior mean.
    """
    _, variance = segment_means(data, t)
    return np.cumsum((posterior * variance / NOISE**2)[::-1])[::-1]


@dataclass(frozen=True)
class Demo:
    data: _Float
    true_mean: _Float
    average: _Float
    estimate: _Float
    posteriors: list[_Float]

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def true_starts(self) -> _Int:
        return np.flatnonzero(np.diff(self.true_mean)) + 1


def simulate() -> Demo:
    data, true_mean = simulate_stream(SEED)
    estimate, posteriors = bocd_estimate(data)
    return Demo(data, true_mean, moving_average(data, WINDOW), estimate, posteriors)


def rms_error(estimate: _Float, true_mean: _Float) -> float:
    return float(np.sqrt(np.mean((estimate - true_mean) ** 2)))


def error_study(runs: int) -> tuple[dict[str, _Float], dict[str, float]]:
    """Error at each number of samples after a true change, and overall.

    Returns the root-mean-square error at 0 to ``AFTER`` samples after each
    true change, for BOCD and the moving averages of ``STUDY_WINDOWS``, and
    over all samples, for BOCD and every window in ``ALL_WINDOWS``.
    """
    squared = {name: np.zeros(AFTER + 1) for name in ["BOCD", *map(str, STUDY_WINDOWS)]}
    total = dict.fromkeys(["BOCD", *map(str, ALL_WINDOWS)], 0.0)
    counts = np.zeros(AFTER + 1)
    samples = 0
    for seed in range(STUDY_SEED, STUDY_SEED + runs):
        data, true_mean = simulate_stream(seed)
        estimates = {"BOCD": bocd_estimate(data)[0]}
        for w in ALL_WINDOWS:
            estimates[str(w)] = moving_average(data, w)
        starts = np.flatnonzero(np.diff(true_mean)) + 1
        ends = np.append(starts[1:], data.size)
        for start, end in zip(starts, ends, strict=True):
            lags = np.arange(min(AFTER + 1, end - start))
            counts[lags] += 1
            for name, values in squared.items():
                error = estimates[name][start + lags] - true_mean[start + lags]
                values[lags] += error**2
        for name in total:
            total[name] += float(np.sum((estimates[name] - true_mean) ** 2))
        samples += data.size
    after = {name: np.sqrt(values / counts) for name, values in squared.items()}
    overall = {name: (value / samples) ** 0.5 for name, value in total.items()}
    return after, overall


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


def _density(demo: Demo, levels: _Float) -> _Float:
    """BOCD's posterior density of the current mean, as an RGBA image."""
    density = np.empty((levels.size, demo.size))
    for t, posterior in enumerate(demo.posteriors):
        means, variance = segment_means(demo.data, t)
        z = (levels[:, None] - means) ** 2 / variance
        density[:, t] = np.exp(-0.5 * z) / np.sqrt(variance) @ posterior
    density /= density.max(axis=0)  # Each column peaks at one.
    image = np.zeros((levels.size, demo.size, 4))
    image[..., :3] = [int(BOCD_COLOUR[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    image[..., 3] = 0.45 * density**0.8
    return image


class Panels:
    """Every panel of the figure, drawn up to a given sample."""

    def __init__(self, fig: Any, demo: Demo):
        self.demo = demo
        slots = fig.add_gridspec(
            2,
            2,
            width_ratios=(1.75, 1),
            left=0.06,
            right=0.985,
            top=0.89,
            bottom=0.085,
            hspace=0.42,
            wspace=0.17,
        )
        low = float(min(demo.data.min(), demo.true_mean.min())) - 0.5
        high = float(max(demo.data.max(), demo.true_mean.max())) + 0.5
        self.limits = (low, high)
        self.stream_lines: list[tuple[Any, Any]] = []
        self.change_lines: list[tuple[Any, int]] = []
        average_ax = fig.add_subplot(slots[0, 0])
        self._average(average_ax)
        self._bocd(fig.add_subplot(slots[1, 0], sharex=average_ax))
        self._weights(fig.add_subplot(slots[:, 1]))

    def _stream(self, ax: Any, title: str) -> None:
        """Data, true mean and true changes, shared by both stream panels."""
        _grid(ax)
        ax.set_title(title)
        (data,) = ax.plot([], [], color=FAINT, linewidth=0.8, label="observation")
        (truth,) = ax.plot([], [], color=INK, linewidth=1.6, label="true mean")
        self.stream_lines.append((data, truth))
        for start in self.demo.true_starts:
            line = ax.axvline(start, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
            self.change_lines.append((line, int(start)))
        ax.set_xlim(-0.5, self.demo.size - 0.5)
        ax.set_ylim(*self.limits)
        ax.set_ylabel("Level (noise sd)")

    def _average(self, ax: Any) -> None:
        from matplotlib.patches import Rectangle

        self._stream(ax, f"Moving average of the last {WINDOW} samples")
        self.window = Rectangle(
            (0, 0),
            WINDOW,
            1,
            transform=ax.get_xaxis_transform(),
            color=AVERAGE_COLOUR,
            alpha=0.12,
            linewidth=0,
            label="its window",
        )
        ax.add_patch(self.window)
        (self.average_line,) = ax.plot(
            [], [], color=AVERAGE_COLOUR, linewidth=2, label="moving average"
        )
        ax.legend(loc="upper left", ncols=4)
        ax.tick_params(labelbottom=False)
        self.sample_text = ax.text(
            1.0, 1.04, "", transform=ax.transAxes, ha="right", va="bottom"
        )

    def _bocd(self, ax: Any) -> None:
        self._stream(ax, "BOCD: estimate of the current mean")
        levels = np.linspace(*self.limits, 300)
        self.density = _density(self.demo, levels)
        self.image = ax.imshow(
            np.zeros_like(self.density),
            extent=(-0.5, self.demo.size - 0.5, *self.limits),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            zorder=1,
        )
        (self.estimate_line,) = ax.plot(
            [], [], color=BOCD_COLOUR, linewidth=2, label="BOCD estimate", zorder=3
        )
        ax.fill_between(
            [], [], color=BOCD_COLOUR, alpha=0.3, label="posterior of the mean"
        )
        ax.legend(loc="upper left", ncols=4)
        ax.set_xlabel("Sample")

    def _weights(self, ax: Any) -> None:
        _grid(ax)
        ax.set_title("Weight of each past sample in the estimate now")
        edges = np.arange(LAGS + 1) - 0.5
        self.bocd_bars = ax.stairs(
            np.zeros(LAGS), edges, fill=True, color=BOCD_COLOUR, alpha=0.8, label="BOCD"
        )
        (self.average_weights,) = ax.plot(
            [], [], color=AVERAGE_COLOUR, linewidth=2, label="moving average"
        )
        self.last_change = ax.axvline(
            0, color=INK, linestyle="--", linewidth=1, visible=False
        )
        self.last_change_text = ax.text(
            0,
            0.97,
            "last true change",
            transform=ax.get_xaxis_transform(),
            va="top",
            fontsize=8,
            visible=False,
        )
        self.off_scale = ax.text(
            1.5, TOP_WEIGHT * 0.97, "", va="top", fontsize=8, color=INK
        )
        ax.legend(loc="center right")
        ax.set_xlim(-0.5, LAGS - 0.5)
        ax.set_ylim(0, TOP_WEIGHT)
        ax.set_xlabel("Samples ago")

    def show(self, t: int) -> None:
        """Draw what both methods know after sample ``t``."""
        demo = self.demo
        samples = np.arange(t + 1)
        for data, truth in self.stream_lines:
            data.set_data(samples, demo.data[: t + 1])
            truth.set_data(samples, demo.true_mean[: t + 1])
        for line, start in self.change_lines:
            line.set_visible(start <= t)
        self.average_line.set_data(samples, demo.average[: t + 1])
        first = max(0, t + 1 - WINDOW)
        self.window.set_x(first - 0.5)
        self.window.set_width(t + 1 - first)
        self.estimate_line.set_data(samples, demo.estimate[: t + 1])
        shown = self.density.copy()
        shown[:, t + 1 :, 3] = 0
        self.image.set_data(shown)
        self.sample_text.set_text(f"Sample {t}")

        weights = np.zeros(LAGS)
        found = sample_weights(demo.data, t, demo.posteriors[t])[:LAGS]
        weights[: found.size] = found
        self.bocd_bars.set_data(weights)
        top = weights.max()
        self.off_scale.set_text(
            f"top weight {top:.2f}, off scale" if top > TOP_WEIGHT else ""
        )
        span = min(WINDOW, t + 1)
        self.average_weights.set_data([-0.5, span - 0.5], [1 / span, 1 / span])
        earlier = demo.true_starts[demo.true_starts <= t]
        visible = bool(earlier.size) and t - int(earlier[-1]) < LAGS
        if visible:
            ago = t - int(earlier[-1])
            self.last_change.set_xdata([ago, ago])
            # Keep the label inside the panel: right of the line, or left of it
            # near the right edge.
            right = ago < 0.7 * LAGS
            self.last_change_text.set_x(ago + 1.5 if right else ago - 1.5)
            self.last_change_text.set_ha("left" if right else "right")
        self.last_change.set_visible(visible)
        self.last_change_text.set_visible(visible)


def _titles(fig: Any) -> None:
    fig.text(
        0.012,
        0.955,
        "Tracking the level of a stepped signal: BOCD against a moving average",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )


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
    """Save an animation that follows the stream sample by sample."""
    from PIL import Image

    plt = _pyplot()
    fig = plt.figure(figsize=(12.5, 7.5), dpi=96)
    panels = Panels(fig, demo)
    _titles(fig)
    frames = list(range(WINDOW - 1, demo.size, stride))
    if frames[-1] != demo.size - 1:
        frames.append(demo.size - 1)
    images = []
    for t in frames:
        panels.show(t)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)

    # One palette for every frame, from the last frame plus swatches of both
    # colours, keeps the colours exact and stable across frames.
    swatches = Image.new("RGB", (80, 40))
    swatches.paste(BOCD_COLOUR, (0, 0, 40, 40))
    swatches.paste(AVERAGE_COLOUR, (40, 0, 80, 40))
    last = images[-1]
    sample = Image.new("RGB", (last.width + swatches.width, last.height), SURFACE)
    sample.paste(last, (0, 0))
    sample.paste(swatches, (last.width, 0))
    palette = sample.quantize(colors=256, dither=Image.Dither.NONE)
    quantized = [
        image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images
    ]
    quantized += [quantized[-1]] * (3 * fps)  # Hold the final frame.
    quantized[0].save(
        path, save_all=True, append_images=quantized[1:], duration=1000 // fps, loop=0
    )


def report_study(runs: int) -> None:
    """Print the error over whole streams and at several lags after a change."""
    after, overall = error_study(runs)
    best = min(ALL_WINDOWS, key=lambda w: overall[str(w)])
    print(
        f"Over {runs} streams: BOCD {overall['BOCD']:.3f}, "
        + ", ".join(
            f"moving average of {w} samples {overall[str(w)]:.3f}"
            for w in STUDY_WINDOWS
        )
        + f"; best window {best} samples, {overall[str(best)]:.3f}"
    )
    names = ["BOCD", *map(str, STUDY_WINDOWS)]
    print("Samples after a change | " + " | ".join(names))
    for lag in REPORTED_LAGS:
        print(f"{lag} | " + " | ".join(f"{after[name][lag]:.2f}" for name in names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--png", type=Path, help="save a figure of the whole stream")
    parser.add_argument("--gif", type=Path, help="save an animation here")
    parser.add_argument("--stride", type=int, default=1, help="samples per frame")
    parser.add_argument("--fps", type=int, default=12, help="animation frame rate")
    parser.add_argument(
        "--runs",
        type=int,
        default=0,
        help="simulated streams in the error study (the docs use 200)",
    )
    args = parser.parse_args()

    demo = simulate()
    print(
        f"Root-mean-square error of the level estimate: moving average of {WINDOW} "
        f"samples {rms_error(demo.average, demo.true_mean):.2f}, "
        f"BOCD {rms_error(demo.estimate, demo.true_mean):.2f} (noise sd)"
    )
    if args.runs > 0:
        report_study(args.runs)
    if args.png is not None:
        save_figure(demo, args.png)
    if args.gif is not None:
        save_animation(demo, args.gif, args.stride, args.fps)


if __name__ == "__main__":
    main()
