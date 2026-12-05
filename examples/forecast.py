"""Forecast the timing of the next boundary from the run-length posterior."""

import numpy as np

from bocd_weibull import BOCPD, NormalGamma, WeibullHazard, time_to_next_change


def main() -> None:
    rng = np.random.default_rng(61)
    detector = BOCPD(NormalGamma(0, 1, 2, 0.25), WeibullHazard(40, 2.5))
    for sample in rng.normal(0.0, 0.3, size=35):
        detector.update(sample)

    forecast = time_to_next_change(detector, horizon=15)
    print(f"P(change on step 1) = {forecast.pmf[0]:.3f}")
    print(f"P(change within 15 steps) = {forecast.cdf[-1]:.3f}")
    print(f"P(change after step 15) = {forecast.tail_probability:.3f}")


if __name__ == "__main__":
    main()
