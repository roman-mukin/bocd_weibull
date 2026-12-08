"""Detect a Gaussian mean shift and optionally save a posterior heatmap."""

import argparse
from pathlib import Path

import numpy as np

from bocd_weibull import BOCD, GaussianUnknownMean, WeibullHazard

WINDOW = 10  # Samples of evidence an alert may accumulate.
THRESHOLD = 0.9  # Calibrate on in-control data for a target false-alarm rate.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="save posterior heatmap to this path"
    )
    args = parser.parse_args()

    rng = np.random.default_rng(812)
    data = np.repeat([0.0, 3.0], 50) + rng.normal(0, 0.3, size=100)
    detector = BOCD(
        GaussianUnknownMean(0, 9, 0.09), WeibullHazard(50, 2), max_run_length=100
    )
    history = detector.detect(data)
    starts = []
    previous = 0.0
    for index, step in enumerate(history):
        probability = step.recent_change_probability(WINDOW)
        # Alert once, when the probability first rises above the threshold.
        if probability > THRESHOLD and previous <= THRESHOLD:
            # The most probable recent run length dates the new segment.
            age = int(np.argmax(step.run_length_posterior[:WINDOW]))
            starts.append(index - age)
        previous = probability
    print(f"New segments start at sample indices {starts}")

    if args.output is not None:
        from bocd_weibull.plotting import plot_run_length_posterior

        ax = plot_run_length_posterior(history)
        ax.figure.savefig(args.output, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
