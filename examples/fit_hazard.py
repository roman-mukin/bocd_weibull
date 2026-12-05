"""Estimate a discrete Weibull hazard from an unlabeled Gaussian series."""

import numpy as np

from bocd_weibull import GaussianUnknownMean, fit_hazard


def main() -> None:
    rng = np.random.default_rng(14)
    durations = np.ceil(9.0 * rng.weibull(4.0, size=32)).astype(int)
    levels = rng.normal(0, 3, size=durations.size)
    data = np.repeat(levels, durations) + rng.normal(0, 0.2, size=durations.sum())
    fit = fit_hazard(data, GaussianUnknownMean(0, 9, 0.04))
    if not fit.converged:
        raise RuntimeError(fit.message)
    for name, estimate in fit.estimates.items():
        error = None if fit.standard_errors is None else fit.standard_errors[name]
        uncertainty = "unavailable" if error is None else f"{error:.2f}"
        print(f"{name} = {estimate:.2f} (standard error {uncertainty})")
    print(f"Training log evidence = {fit.log_evidence:.2f}")


if __name__ == "__main__":
    main()
