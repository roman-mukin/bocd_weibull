"""Detect a Gaussian mean shift and optionally save a posterior heatmap."""

import argparse
from pathlib import Path

import numpy as np

from bocd_weibull import BOCPD, GaussianUnknownMean, WeibullHazard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="save posterior heatmap to this path"
    )
    args = parser.parse_args()

    rng = np.random.default_rng(812)
    data = np.repeat([0.0, 3.0], 50) + rng.normal(0, 0.3, size=100)
    detector = BOCPD(GaussianUnknownMean(0, 9, 0.09), WeibullHazard(50, 2))
    history = detector.detect(data)
    boundaries = [
        i
        for i, step in enumerate(history)
        if (step.previous_change_probability or 0) > 0.6
    ]
    print(f"Detected boundaries before sample indices {boundaries}")

    if args.output is not None:
        from bocd_weibull.plotting import plot_run_length_posterior

        ax = plot_run_length_posterior(history)
        ax.figure.savefig(args.output, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
