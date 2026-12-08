"""Model a device whose changes become more frequent as it ages.

The change points follow a power law process in device age: the hazard
clock keeps running across changes instead of restarting. Fitting both
clocks shows which one the data support. The device clock then forecasts
more changes as the device approaches the end of its life.
"""

import numpy as np
from numpy.typing import NDArray

from bocd_weibull import (
    BOCD,
    GaussianUnknownMean,
    WeibullHazard,
    fit_hazard,
    prob_change_within,
)

# (age / SCALE)**SHAPE changes are expected by each device age, in samples.
SCALE, SHAPE = 150.0, 2.5


def simulate(size: int = 600) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Return the signal and the samples that start a new segment."""
    rng = np.random.default_rng(3)
    probability = np.exp(WeibullHazard(SCALE, SHAPE).log_hazard(np.arange(size - 1)))
    changes = rng.random(size - 1) < probability
    segment = np.concatenate(([0], np.cumsum(changes)))
    levels = rng.normal(0, 3, size=segment[-1] + 1)
    signal = levels[segment] + rng.normal(0, 0.2, size=size)
    return signal, np.flatnonzero(changes) + 1


def main() -> None:
    data, starts = simulate()
    counts, _ = np.histogram(starts, bins=[0, 200, 400, 600])
    print(f"True changes at device ages 0-199, 200-399, 400-599: {counts.tolist()}")

    model = GaussianUnknownMean(mu0=0, prior_variance=9, observation_variance=0.04)
    device = fit_hazard(data, model, clock="device")
    renewal = fit_hazard(data, model)
    if not (device.converged and renewal.converged):
        raise RuntimeError("a hazard fit did not converge")
    intervals = device.confidence_intervals()
    for name, estimate in device.estimates.items():
        interval = (
            "unavailable"
            if intervals is None
            else f"[{intervals[name][0]:.1f}, {intervals[name][1]:.1f}]"
        )
        print(f"Device clock {name} = {estimate:.1f}, 95% interval {interval}")
    print(
        f"Log evidence: device clock {device.log_evidence:.1f}, "
        f"run-length clock {renewal.log_evidence:.1f}"
    )

    detector = BOCD(model, device.hazard, clock="device")
    for age, sample in enumerate(data):
        detector.update(sample)
        if age in (199, 399, 599):
            within = prob_change_within(detector, 20)
            print(f"At device age {age}: P(change within 20 samples) = {within:.2f}")


if __name__ == "__main__":
    main()
