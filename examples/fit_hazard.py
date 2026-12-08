"""Estimate a discrete Weibull hazard from an unlabeled Gaussian series."""

import numpy as np

from bocd_weibull import NormalGamma, fit_hazard


def main() -> None:
    rng = np.random.default_rng(14)
    durations = np.ceil(9.0 * rng.weibull(4.0, size=32)).astype(int)
    levels = rng.normal(0, 3, size=durations.size)
    data = np.repeat(levels, durations) + rng.normal(0, 0.2, size=durations.sum())
    # NormalGamma learns each segment's variance. A fixed variance that is
    # too small would explain noise with extra changes and bias the hazard.
    fit = fit_hazard(data, NormalGamma(mu0=0, kappa=0.1, alpha=2, beta=0.04))
    if not fit.converged:
        raise RuntimeError(fit.message)
    intervals = fit.confidence_intervals()
    for name, estimate in fit.estimates.items():
        interval = (
            "unavailable"
            if intervals is None
            else f"[{intervals[name][0]:.2f}, {intervals[name][1]:.2f}]"
        )
        print(f"{name} = {estimate:.2f}, 95% interval {interval}")
    print(f"Training log evidence = {fit.log_evidence:.2f}")


if __name__ == "__main__":
    main()
