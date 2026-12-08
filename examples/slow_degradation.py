"""Detect a slow drift with the probability of a change since the start.

The stream is healthy for 400 samples. Its mean then drifts upward by 0.01
noise standard deviations per sample. The detector needs tens of samples to
become confident, so the start of the drift has left a ten-sample alert
window by then and the windowed alert stays low. The probability of a change
since the start of monitoring keeps counting the drift and raises the alarm.

Use ``--runs`` to repeat the experiment over several drift rates and
``--output`` to save a figure of the single stream.
"""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bocd_weibull import BOCD, ConstantHazard, GaussianUnknownMean, StepResult

# --8<-- [start:detector]
HEALTHY, DRIFTING = 400, 400  # Samples before and after the drift begins.
RATE = 0.01  # Drift of the mean, in noise standard deviations per sample.
RATES = (0.0025, 0.005, 0.01, 0.02, 0.04)  # Drift rates for --runs.
SEED = 29
WINDOW, WINDOW_THRESHOLD = 10, 0.9  # The windowed alert of the quick start.
# Each healthy sample adds a little false-alarm risk to the change since the
# start, so it needs a stricter threshold. Calibrate it on healthy data that
# last as long as the expected healthy period.
SINCE_START_THRESHOLD = 0.99


def simulate(rate: float, seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return noisy observations and their true mean."""
    mean = np.concatenate((np.zeros(HEALTHY), rate * np.arange(DRIFTING)))
    return mean + np.random.default_rng(seed).normal(size=mean.size), mean


def monitor(data: NDArray[np.float64]) -> list[StepResult]:
    # Unit noise variance, a broad prior on each segment's mean, and about one
    # change per 500 samples a priori. Without a cap the change since the
    # start stays available for the whole stream.
    detector = BOCD(GaussianUnknownMean(0, 9, 1), ConstantHazard(500))
    return detector.detect(data)


def estimated_start(step: StepResult) -> int:
    """Median start index of the current segment, given a change since the start."""
    index = step.n_steps - 1
    # Ages index - 1, ..., 0 put the start at indices 1, ..., index.
    started = np.cumsum(step.run_length_posterior[:index][::-1])
    return 1 + int(np.searchsorted(started, started[-1] / 2))


def first_alarm(probability: NDArray[np.float64], threshold: float) -> int | None:
    above = np.flatnonzero(probability > threshold)
    return int(above[0]) if above.size else None


def alerts(
    history: list[StepResult],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    windowed = np.array([step.recent_change_probability(WINDOW) for step in history])
    since_start = np.array([step.change_since_start_probability() for step in history])
    return windowed, since_start


# --8<-- [end:detector]


def study(runs: int) -> None:
    """Print alarm statistics over ``runs`` streams for each drift rate."""
    print(
        f"{'drift rate':>10} | {'window alert':>12} | {'false alarm':>11} | "
        f"{'detected':>8} | {'median delay':>12} | {'drift at alarm':>14} | "
        f"{'start dated late by':>19}"
    )
    for rate in RATES:
        window_fired = false_alarms = 0
        delays, drifts, late = [], [], []
        for seed in range(runs):
            data, mean = simulate(rate, seed)
            history = monitor(data)
            windowed, since_start = alerts(history)
            window_fired += bool(np.any(windowed[HEALTHY:] > WINDOW_THRESHOLD))
            alarm = first_alarm(since_start, SINCE_START_THRESHOLD)
            if alarm is None:
                continue
            if alarm < HEALTHY:
                false_alarms += 1
                continue
            delays.append(alarm - HEALTHY)
            drifts.append(mean[alarm])
            late.append(estimated_start(history[alarm]) - HEALTHY)
        print(
            f"{rate:>10g} | {window_fired / runs:>12.0%} | "
            f"{false_alarms / runs:>11.0%} | {len(delays) / runs:>8.0%} | "
            f"{np.median(delays) if delays else np.nan:>12.0f} | "
            f"{np.median(drifts) if drifts else np.nan:>14.2f} | "
            f"{np.median(late) if late else np.nan:>19.0f}"
        )


def plot(
    data: NDArray[np.float64],
    mean: NDArray[np.float64],
    history: list[StepResult],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    ink, secondary, grid = "#191919", "#666666", "#e7e7e7"
    model, second, truth = "#257de0", "#00b894", "#f47230"
    blues = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd")
    blues += ("#1757ac", "#0e3d7e")
    floor = 1e-6  # Lowest probability on the logarithmic colour scale.
    windowed, since_start = alerts(history)
    alarm = first_alarm(since_start, SINCE_START_THRESHOLD)
    sample = np.arange(data.size)

    fig, axes = plt.subplots(
        3, 1, figsize=(9, 7.2), sharex=True, height_ratios=(1, 1.1, 0.9)
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=secondary, labelsize=8)
    signal, heatmap, probability = axes

    signal.plot(sample, data, color="#9c9c9c", linewidth=0.6)
    signal.plot(sample, mean, color=truth, linewidth=2)
    signal.axvline(HEALTHY, color=truth, linewidth=1, linestyle=(0, (4, 3)))
    signal.text(
        HEALTHY - 5, 8.6, "drift begins", color=ink, fontsize=8, ha="right", va="top"
    )
    if alarm is not None:
        for ax in axes:
            ax.axvline(alarm, color=model, linewidth=1.5)
        signal.text(
            alarm + 7,
            8.6,
            f"alarm, drift {mean[alarm]:.2f} sd",
            color=ink,
            fontsize=8,
            va="top",
        )
    signal.set_ylim(-3.5, 9)
    signal.set_ylabel("signal (noise sd)", color=secondary)
    signal.set_title(
        f"Mean drifts {RATE} noise sd per sample", loc="left", fontsize=10, color=ink
    )
    signal.grid(color=grid)

    posterior = np.full((data.size, data.size), np.nan)
    for index, step in enumerate(history):
        posterior[: step.run_length_posterior.size, index] = step.run_length_posterior
    image = heatmap.imshow(
        np.clip(posterior, floor, 1),
        origin="lower",
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("blues", blues),
        norm=LogNorm(floor, 1),
        extent=(-0.5, data.size - 0.5, -0.5, data.size - 0.5),
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, cax=heatmap.inset_axes((1.01, 0, 0.012, 1)))
    colorbar.ax.tick_params(colors=secondary, labelsize=7)
    heatmap.set_ylabel("run length (log colour)", color=secondary)
    heatmap.set_title(
        "Run-length posterior: after the alarm the drift is cut into short segments",
        loc="left",
        fontsize=10,
        color=ink,
    )

    probability.plot(sample, since_start, color=model, linewidth=2)
    probability.plot(sample, windowed, color=second, linewidth=2)
    probability.axhline(
        SINCE_START_THRESHOLD, color=secondary, linewidth=1, linestyle=(0, (4, 3))
    )
    probability.text(
        data.size,
        1.03,
        "change since the start",
        color=ink,
        fontsize=8,
        ha="right",
        va="bottom",
    )
    probability.text(
        data.size,
        0.12,
        f"change in the last {WINDOW} samples",
        color=ink,
        fontsize=8,
        ha="right",
        va="bottom",
    )
    probability.text(
        10,
        SINCE_START_THRESHOLD - 0.03,
        f"threshold {SINCE_START_THRESHOLD}",
        color=secondary,
        fontsize=7.5,
        va="top",
    )
    probability.set_ylim(0, 1.15)
    probability.set_xlim(0, data.size - 1)
    probability.set_xlabel("sample", color=secondary)
    probability.set_ylabel("probability", color=secondary)
    probability.grid(color=grid)

    fig.subplots_adjust(left=0.08, right=0.92, top=0.95, bottom=0.07, hspace=0.3)
    fig.savefig(output, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=0, help="streams per drift rate")
    parser.add_argument("--output", type=Path, help="save a figure to this path")
    args = parser.parse_args()

    data, mean = simulate(RATE, SEED)
    history = monitor(data)
    windowed, since_start = alerts(history)
    print(f"Largest {WINDOW}-sample alert probability: {windowed.max():.2f}")
    alarm = first_alarm(since_start, SINCE_START_THRESHOLD)
    if alarm is None:
        print("No alarm")
    else:
        print(
            f"P(change since start) passes {SINCE_START_THRESHOLD} at sample "
            f"{alarm}, {alarm - HEALTHY} samples after the drift began, "
            f"when the mean had drifted {mean[alarm]:.2f} sd"
        )
        print(f"Estimated start of the drift: sample {estimated_start(history[alarm])}")

    if args.runs > 0:
        study(args.runs)
    if args.output is not None:
        plot(data, mean, history, args.output)


if __name__ == "__main__":
    main()
